"""OpenAI Embeddings: `/v1/embeddings`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_compat import embeddings, errors
from stuntllm.protocols.openai_compat.http import RATE_LIMIT_NAMES, response_headers, stream_headers
from stuntllm.protocols.openai_compat.request import embeddings_description
from stuntllm.specs import openai_embeddings as embeddings_spec


class OpenAIEmbeddingsCodec(Codec):
    """OpenAI Embeddings: one JSON body, never a stream."""

    name: ClassVar[str] = "openai_embeddings"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = RATE_LIMIT_NAMES

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/embeddings", "embeddings"),
            Route("POST", "/embeddings", "embeddings"),
        )

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        return embeddings_spec.validate

    def parse(self, request: IncomingRequest) -> RequestDescription:
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return embeddings_description(self.name, request.operation, body)

    def encode(self, plan: ResponsePlan) -> Response:
        response = embeddings.embedding_response(plan)
        return Response(
            status=response.status,
            headers=(*response.headers, *response_headers(plan.id)),
            body=response.body,
        )

    def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        """Embeddings has no stream, so an embeddings request is never a streaming one."""
        raise NotImplementedError("Embeddings does not stream")

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return stream_headers(plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        raise NotImplementedError("Embeddings does not stream")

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
