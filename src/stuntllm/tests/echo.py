"""A codec made for tests of the server: as small as a codec can be."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, TextBlock, pieces
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, Route, json_response
from stuntllm.transports import sse

KIND_STATUS: dict[ErrorKind, int] = {
    ErrorKind.INVALID_REQUEST: 400,
    ErrorKind.UNAUTHORIZED: 401,
    ErrorKind.CONTEXT_TOO_LONG: 400,
    ErrorKind.RATE_LIMIT: 429,
    ErrorKind.SERVER_ERROR: 500,
    ErrorKind.OVERLOADED: 529,
    ErrorKind.CONTENT_FILTER: 200,
}
"""This codec's own status per error kind, the base one except for `overloaded`."""


def text_of(plan: ResponsePlan) -> str:
    return "".join(block.text for block in plan.blocks if isinstance(block, TextBlock))


class EchoCodec(Codec):
    """Answers a JSON echo of the plan; streams it as server-sent events."""

    name: ClassVar[str] = "echo"

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/echo", "echo"),
            Route("POST", "/echo", "echo"),
            Route("GET", "/v1/ping", "ping"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "ping":
            return RequestDescription(protocol=self.name, operation="ping")
        body = request.json or {}
        return RequestDescription(
            protocol=self.name,
            operation="echo",
            model=str(body.get("model", "")),
            stream=bool(body.get("stream")),
            body_markers=(body.get("messages"), body.get("metadata")),
        )

    def encode(self, plan: ResponsePlan) -> Response:
        return json_response(
            {
                "id": plan.id,
                "model": plan.request.model,
                "text": text_of(plan),
                "stop": plan.stop,
                "usage": plan.usage.model_dump(),
            },
            self._headers(plan),
        )

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        yield sse.frame({"type": "start", "id": plan.id})
        for piece in pieces(text_of(plan)):
            yield sse.frame({"type": "delta", "text": piece})
        yield sse.frame({"type": "stop", "usage": plan.usage.model_dump()})
        yield sse.DONE

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return (("content-type", sse.CONTENT_TYPE), *sse.STREAM_HEADERS, *self._headers(plan))

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.frame({"type": "error", "error": {"kind": kind.value}})

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        headers = self._headers(None)
        if retry_after is not None:
            headers.append(("retry-after", str(retry_after)))
        body = {"error": {"kind": kind.value, "message": message or kind.value}}
        return json_response(body, headers, status if status is not None else KIND_STATUS[kind])

    def _headers(self, plan: ResponsePlan | None) -> list[tuple[str, str]]:
        return [("x-request-id", plan.id if plan is not None else "")]
