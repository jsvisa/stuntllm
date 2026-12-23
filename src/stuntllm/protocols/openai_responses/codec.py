"""OpenAI Responses API: `/v1/responses`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import errors, responses
from stuntllm.protocols.openai_compat.http import RATE_LIMIT_NAMES, response_headers, stream_headers
from stuntllm.protocols.openai_compat.request import responses_description
from stuntllm.specs import openai_responses as responses_spec


class OpenAIResponsesCodec(Codec):
    """OpenAI's Responses API: JSON bodies, named server-sent events with sequence numbers."""

    name: ClassVar[str] = "openai_responses"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = RATE_LIMIT_NAMES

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

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        return errors.missing_model(model, request_id=token_hex())
