"""OpenAI Responses API: `/v1/responses`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import errors, responses
from stuntllm.protocols.openai_compat.http import RATE_LIMIT_NAMES, response_headers, stream_headers
from stuntllm.protocols.openai_compat.request import responses_description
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
    error["message"] = LIMIT_MESSAGES[kind]
    return {"error": error}


class OpenAIResponsesCodec(Codec):
    """OpenAI's Responses API: JSON bodies, named server-sent events with sequence numbers."""

    name: ClassVar[str] = "openai_responses"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = RATE_LIMIT_NAMES
    answers: ClassVar[frozenset[ErrorKind]] = frozenset(
        {ErrorKind.USAGE_LIMIT, ErrorKind.USAGE_NOT_INCLUDED}
    )
    usage_headers: ClassVar[tuple[RateLimitHeader, ...]] = USAGE_HEADERS

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/responses", "responses"),
            Route("POST", "/responses", "responses"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return responses_description(self.name, request.operation, body)

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        return responses_spec.validate

    def encode(self, plan: ResponsePlan) -> Response:
        body = responses.response_object(plan, responses.STATUSES[plan.stop])
        return json_response(body, response_headers(plan.id))

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for event in responses.events(plan):
            yield responses.frame(event)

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
