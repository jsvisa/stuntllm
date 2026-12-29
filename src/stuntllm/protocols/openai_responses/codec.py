"""OpenAI Responses API: `/v1/responses`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar

from stuntllm.core import jsonio
from stuntllm.core.directives import Directive
from stuntllm.core.faults import ErrorKind, FaultKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import errors, responses
from stuntllm.protocols.openai_compat.http import RATE_LIMIT_NAMES, response_headers, stream_headers
from stuntllm.protocols.openai_compat.request import ResponsesRequest, responses_description
from stuntllm.protocols.openai_responses.store import Owner, ResponseStore
from stuntllm.specs import openai_responses as responses_spec

USAGE_HEADERS: tuple[RateLimitHeader, ...] = (
    ("x-codex-primary-used-percent", "five_hour", "used_percent"),
    ("x-codex-primary-window-minutes", "five_hour", "window_minutes"),
    ("x-codex-primary-reset-at", "five_hour", "reset"),
    ("x-codex-secondary-used-percent", "seven_day", "used_percent"),
    ("x-codex-secondary-window-minutes", "seven_day", "window_minutes"),
    ("x-codex-secondary-reset-at", "seven_day", "reset"),
)
"""The usage headers ChatGPT's backend sends Codex: `primary` is the five-hour window and
`secondary` the seven-day one. Sent when a test sets a window's values."""

LIMIT_MESSAGES: dict[ErrorKind, str] = {
    ErrorKind.USAGE_LIMIT: "You've reached your plan's usage limit.",
    ErrorKind.USAGE_NOT_INCLUDED: "Codex is not included in your plan.",
}
"""Placeholders: the backend's own texts were not recorded."""

WINDOW_MINUTES = {"five_hour": 300, "seven_day": 10080}


def usage_limit_body(plan: ResponsePlan) -> dict[str, Any]:
    """The 429 ChatGPT's backend sends Codex for a plan's limit.

    Codex classes the error by `type`, picks its copy by `plan_type`, and reads `resets_at` as
    seconds since the epoch — a number: a date in text makes it give up on the whole error.
    """
    kind = plan.error if plan.error is not None else ErrorKind.USAGE_LIMIT
    window = plan.directive.window or "five_hour"
    error: dict[str, Any] = {
        "type": "usage_limit_reached" if kind is ErrorKind.USAGE_LIMIT else "usage_not_included",
        "plan_type": plan.directive.plan or ("pro" if kind is ErrorKind.USAGE_LIMIT else "free"),
    }
    if kind is ErrorKind.USAGE_LIMIT:
        used = getattr(plan.rate_limits, window)
        if used is not None and used.reset is not None:
            error["resets_at"] = used.reset
        error["limit_window_minutes"] = WINDOW_MINUTES[window]
    error["message"] = plan.error_message or LIMIT_MESSAGES[kind]
    return {"error": error}


NOT_FOUND = "Response with id '{id}' not found."
"""What a retrieval or a deletion of a Response that is not there says, with a 404.
INFERRED: OpenAI's OpenAPI file gives the 404 and no text; the wording is as a user published
it (https://github.com/BerriAI/litellm/issues/34422, from Azure OpenAI)."""

PREVIOUS_NOT_FOUND = "Previous response with id '{id}' not found."
"""What a request that follows such a Response says, with a 400. INFERRED: the code
`previous_response_not_found` is named in the official Python SDK
(`openai/lib/responses_websocket/README.md`); the status, `param` and wording are as users
published them (https://github.com/Soju06/codex-lb/issues/395,
https://github.com/Brontir/NInferno/issues/513)."""

NOT_STREAMED = "stuntllm does not stream a retrieved response."


ID_PREFIX = "resp_"
"""How a Response's id starts, the mock's and the vendor's alike (the examples of OpenAI's
OpenAPI file). The routes that name one take no other segment."""


class PreviousResponseNotFoundError(RefusedError):
    """The request follows a Response that is not kept."""

    def __init__(self, response_id: str) -> None:
        super().__init__(ErrorKind.INVALID_REQUEST, PREVIOUS_NOT_FOUND.format(id=response_id))


class OwnedRequest(ResponsesRequest):
    """A Responses request, with whose it is."""

    owner: Owner = ("", "")


class StoredRequest(RequestDescription):
    """A request that names a stored Response, to retrieve or delete it."""

    response_id: str
    owner: Owner


class OpenAIResponsesCodec(Codec):
    """OpenAI's Responses API: JSON bodies, named server-sent events with sequence numbers."""

    name: ClassVar[str] = "openai_responses"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = RATE_LIMIT_NAMES
    answers: ClassVar[frozenset[ErrorKind]] = frozenset(
        {ErrorKind.USAGE_LIMIT, ErrorKind.USAGE_NOT_INCLUDED}
    )
    usage_headers: ClassVar[tuple[RateLimitHeader, ...]] = USAGE_HEADERS

    def __init__(self) -> None:
        self.responses = ResponseStore()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/responses", "responses"),
            Route("GET", "/v1/responses/{response_id}", "retrieve", param_prefix=ID_PREFIX),
            Route("DELETE", "/v1/responses/{response_id}", "delete", param_prefix=ID_PREFIX),
            Route("POST", "/responses", "responses"),
            Route("GET", "/responses/{response_id}", "retrieve", param_prefix=ID_PREFIX),
            Route("DELETE", "/responses/{response_id}", "delete", param_prefix=ID_PREFIX),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        owner = (request.label, request.account)
        if request.operation != "responses":
            if dict(request.query).get("stream") == "true":
                raise RefusedError(ErrorKind.INVALID_REQUEST, NOT_STREAMED)
            return StoredRequest(
                protocol=self.name,
                operation=request.operation,
                response_id=request.params["response_id"],
                owner=owner,
                carries_tokens=False,
                carries_answer=False,
            )
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        described = responses_description(self.name, request.operation, body)
        return OwnedRequest(**dict(described), owner=owner)

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        return responses_spec.validate if request.operation == "responses" else None

    def names_model(self, request: IncomingRequest) -> bool:
        return request.operation == "responses"

    def settle(self, request: RequestDescription, directive: Directive) -> RequestDescription:
        """With providers declared, refuse to follow a Response that is not kept. The bare
        mock answers any `previous_response_id`."""
        if not (self.standing_in and isinstance(request, OwnedRequest)):
            return request
        previous = request.previous_response_id
        if previous is not None and self.responses.get(request.owner, previous) is None:
            raise PreviousResponseNotFoundError(previous)
        return request

    def refused(self, request: IncomingRequest, error: RefusedError) -> Response:
        if not isinstance(error, PreviousResponseNotFoundError):
            return super().refused(request, error)
        # This refusal alone names its parameter and has a code of its own.
        body = errors.responses_error_body(error.kind, error.message)
        body["error"].update(param="previous_response_id", code="previous_response_not_found")
        return json_response(body, response_headers(token_hex()), 400)

    def encode(self, plan: ResponsePlan) -> Response:
        if isinstance(plan.request, StoredRequest):
            return self._stored(plan, plan.request)
        body = responses.response_object(plan, responses.STATUSES[plan.stop])
        self._keep(plan, body)
        return json_response(body, response_headers(plan.id))

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for event in responses.events(plan):
            if event["type"] in ("response.completed", "response.incomplete"):
                self._keep(plan, event["response"])
            yield responses.frame(event)

    def reset(self) -> None:
        self.responses.reset()

    def _keep(self, plan: ResponsePlan, body: dict[str, Any]) -> None:
        """Keep a Response whose answer is made whole, unless the request asked not to.

        It is kept when it is made, just before its first byte is sent: a client that leaves
        during a wait before that leaves nothing kept, and one that leaves a paced stream half
        way (`client_left` in the log) leaves it kept whole. INFERRED: what the vendor keeps
        then is not published."""
        request = plan.request
        if not (isinstance(request, OwnedRequest) and request.store):
            return
        broken = {FaultKind.CUT, FaultKind.TRUNCATE}
        if request.stream:
            broken.add(FaultKind.MIDSTREAM)
        if plan.fault is None or plan.fault.kind not in broken:
            self.responses.put(request.owner, body["id"], jsonio.dumps(body).encode())

    def _stored(self, plan: ResponsePlan, request: StoredRequest) -> Response:
        """The answer to a retrieval or a deletion."""
        owner, response_id = request.owner, request.response_id
        headers = response_headers(plan.id)
        if request.operation == "delete":
            if self.responses.drop(owner, response_id):
                # The body as OpenAI's OpenAPI file defines `deleteResponse`; the SDK reads none.
                deleted = {"id": response_id, "object": "response.deleted", "deleted": True}
                return json_response(deleted, headers)
        elif (kept := self.responses.get(owner, response_id)) is not None:
            return Response(
                status=200, headers=(("content-type", "application/json"), *headers), body=kept
            )
        return self.error(ErrorKind.INVALID_REQUEST, NOT_FOUND.format(id=response_id), status=404)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return stream_headers(plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return responses.frame(responses.failed_event(plan, kind, after))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return errors.error_response(
            kind,
            message,
            status,
            retry_after,
            request_id=token_hex(),
            table=errors.RESPONSES_ERRORS,
            body_of=errors.responses_error_body,
        )

    def limit_error(self, plan: ResponsePlan) -> Response:
        return json_response(usage_limit_body(plan), response_headers(token_hex()), 429)

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        return errors.missing_model(model, request_id=token_hex())
