"""Anthropic Messages: `/v1/messages` and `/v1/messages/count_tokens`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers, message
from stuntllm.protocols.anthropic_compat.request import describe
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.specs import anthropic_messages as messages_spec
from stuntllm.transports import sse

MESSAGES = "/v1/messages"
COUNT_TOKENS = "/v1/messages/count_tokens"


class AnthropicMessagesCodec(Codec):
    """Anthropic Messages: JSON bodies, server-sent event streams."""

    name: ClassVar[str] = "anthropic_messages"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = message.RATE_LIMIT_NAMES
    answers: ClassVar[frozenset[ErrorKind]] = frozenset({ErrorKind.USAGE_LIMIT})
    usage_headers: ClassVar[tuple[RateLimitHeader, ...]] = message.USAGE_HEADERS

    def routes(self) -> tuple[Route, ...]:
        return (Route("POST", MESSAGES, "messages"), Route("POST", COUNT_TOKENS, "count_tokens"))

    def parse(self, request: IncomingRequest) -> RequestDescription:
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        model = body.get("model")
        return describe(
            self.name,
            request.operation,
            model if isinstance(model, str) else "",
            body,
            stream=bool(body.get("stream")),
        )

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        """Anthropic's two bodies: the Message request, and the bare count of one's input."""
        if request.operation == "count_tokens":
            return messages_spec.validate_count
        return messages_spec.validate

    def takes_objects(self, request: RequestDescription) -> bool:
        return request.operation == "messages" and not request.stream

    def encode(self, plan: ResponsePlan) -> Response:
        if plan.request.operation == "count_tokens":
            body: dict[str, Any] = message.count_tokens_body(plan)
        else:
            body = message.message(plan)
        return json_response(body, self._headers(plan.id))

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for name, data in message.events(plan):
            yield sse.named(name, data)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return self._headers(plan.id, stream=True)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.named("error", message.error_body(kind))

    def error(
        self,
        kind: ErrorKind,
        text: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        default_status, _ = message.ERRORS[kind]
        headers = self._headers(token_hex())
        if kind is ErrorKind.RATE_LIMIT:
            headers = [
                (name, "0" if name.endswith("remaining") else value) for name, value in headers
            ]
            headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
        return json_response(
            message.error_body(kind, text),
            headers,
            status if status is not None else default_status,
        )

    def limit_error(self, plan: ResponsePlan) -> Response:
        headers = [
            *self._headers(token_hex()),
            ("anthropic-ratelimit-unified-status", "rejected"),
            ("anthropic-ratelimit-unified-representative-claim", self._claim(plan)),
            ("anthropic-ratelimit-unified-5h-status", self._window_status(plan, "five_hour")),
            ("anthropic-ratelimit-unified-7d-status", self._window_status(plan, "seven_day")),
        ]
        body = message.error_body(ErrorKind.USAGE_LIMIT, plan.error_message)
        return json_response(body, headers, 429)

    def _claim(self, plan: ResponsePlan) -> str:
        return plan.directive.window or "five_hour"

    def _window_status(self, plan: ResponsePlan, window: str) -> str:
        """A window is rejected when the claim names it or the test used all of it."""
        if window == self._claim(plan):
            return "rejected"
        used = getattr(plan.rate_limits, window)
        return "rejected" if used is not None and used.utilization == 1 else "allowed"

    def not_found(self, message: str) -> Response:
        return answers.missing(message, request_id=token_hex())

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        return self.not_found(f"model: {model}")

    def _headers(self, request_id: str, *, stream: bool = False) -> list[tuple[str, str]]:
        headers: list[tuple[str, str]] = [("request-id", f"req_{request_id}")]
        if stream:
            headers = [("content-type", sse.CONTENT_TYPE), *sse.STREAM_HEADERS, *headers]
        headers.extend(message.RATE_LIMIT_HEADERS)
        return headers
