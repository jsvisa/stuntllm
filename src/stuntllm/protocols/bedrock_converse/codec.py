"""Amazon Bedrock Converse: `/model/{modelId}/converse`, `converse-stream` and `count-tokens`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import ClassVar

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_runtime import converse, http
from stuntllm.specs import bedrock_converse as converse_spec


class BedrockConverseCodec(Codec):
    """Bedrock's Converse API: JSON bodies, streams in AWS event stream framing."""

    name: ClassVar[str] = "bedrock_converse"

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/model/{modelId}/converse", "converse"),
            Route("POST", "/model/{modelId}/converse-stream", "converse_stream"),
            Route("POST", "/model/{modelId}/count-tokens", "count_tokens"),
        )

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        """The ConverseRequest schema; CountTokens wraps its API's input and is not checked."""
        if request.operation == "count_tokens":
            return None
        if request.operation == "converse_stream":
            return converse_spec.validate_stream
        return converse_spec.validate

    def parse(self, request: IncomingRequest) -> RequestDescription:
        http.require_sigv4(request)
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        if request.operation == "count_tokens":
            # CountTokens names the API whose input is counted: {"input": {"converse": {...}}}.
            counted = body.get("input")
            if isinstance(counted, dict) and isinstance(counted.get("converse"), dict):
                body = counted["converse"]
        return converse.describe(
            self.name,
            request.operation,
            request.params.get("modelId", ""),
            body,
            stream=request.operation == "converse_stream",
        )

    def takes_objects(self, request: RequestDescription) -> bool:
        return request.operation == "converse"

    def encode(self, plan: ResponsePlan) -> Response:
        if plan.request.operation == "count_tokens":
            body: dict[str, object] = converse.count_tokens_of(plan)
        else:
            body = converse.response_of(plan)
        headers = (
            ("content-type", "application/json"),
            *http.response_headers(http.request_id_of(plan.id)),
        )
        return Response(status=200, headers=headers, body=jsonio.dumps(body).encode())

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for event_type, payload in converse.events_of(plan):
            yield http.event(event_type, payload)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return http.stream_headers(http.request_id_of(plan.id))

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return converse.stream_exception(kind)

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return http.error_response(kind, message, status, retry_after)

    def not_found(self, message: str) -> Response:
        return http.not_found_response(message)

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        return http.missing_model_response()
