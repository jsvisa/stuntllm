"""Amazon Bedrock InvokeModel: `/model/{modelId}/invoke` and `invoke-with-response-stream`.

The body is Anthropic's Messages body: the Messages shape lives in `anthropic_compat`, and this
codec wraps it in Bedrock's routes, headers and error format. A stream sends each Messages
event as one `chunk` of an AWS event stream, its JSON in the chunk's `bytes`.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Sequence
from typing import Any, ClassVar

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import message
from stuntllm.protocols.anthropic_compat.request import describe
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_runtime import http


def chunk(data: dict[str, Any]) -> bytes:
    """One Messages event as a `chunk`: its JSON, base64-encoded, in `bytes`."""
    encoded = base64.b64encode(jsonio.dumps(data).encode()).decode()
    return http.event("chunk", {"bytes": encoded})


class BedrockInvokeCodec(Codec):
    """Bedrock's InvokeModel for Claude: the Messages body, streams in AWS event stream framing."""

    name: ClassVar[str] = "bedrock_invoke"

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/model/{modelId}/invoke", "invoke"),
            Route("POST", "/model/{modelId}/invoke-with-response-stream", "invoke_stream"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        http.require_sigv4(request)
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return describe(
            self.name,
            request.operation,
            request.params.get("modelId", ""),
            body,
            stream=request.operation == "invoke_stream",
        )

    def encode(self, plan: ResponsePlan) -> Response:
        headers = (
            ("content-type", "application/json"),
            *http.response_headers(http.request_id_of(plan.id)),
        )
        body = message.message(plan)
        return Response(status=200, headers=headers, body=jsonio.dumps(body).encode())

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for _, data in message.events(plan):
            yield chunk(data)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return http.stream_headers(http.request_id_of(plan.id))

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return chunk(message.error_body(kind))

    def error(
        self,
        kind: ErrorKind,
        text: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return http.error_response(kind, text, status, retry_after)
