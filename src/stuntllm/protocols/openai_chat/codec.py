"""OpenAI Chat Completions: `/v1/chat/completions`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import chat, errors
from stuntllm.protocols.openai_compat.http import RATE_LIMIT_NAMES, response_headers, stream_headers
from stuntllm.protocols.openai_compat.request import chat_description
from stuntllm.specs import openai_chat as chat_spec
from stuntllm.transports import sse


class OpenAIChatCodec(Codec):
    """OpenAI Chat Completions: JSON bodies, `data:`-only server-sent event streams."""

    name: ClassVar[str] = "openai_chat"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = RATE_LIMIT_NAMES

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/chat/completions", "chat"),
            Route("POST", "/chat/completions", "chat"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return chat_description(self.name, request.operation, body)

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        if request.reasoning_content:
            return chat_spec.validate_with_reasoning
        return chat_spec.validate

    def encode(self, plan: ResponsePlan) -> Response:
        return json_response(chat.completion(plan), response_headers(plan.id))

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for chunk in chat.chunks(plan):
            yield sse.frame(chunk)
        yield sse.DONE

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return stream_headers(plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.frame(errors.error_body(kind))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return errors.error_response(kind, message, status, retry_after, request_id=token_hex())

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        return errors.missing_model(model, request_id=token_hex())
