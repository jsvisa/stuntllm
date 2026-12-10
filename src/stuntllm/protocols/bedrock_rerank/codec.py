"""Amazon Bedrock Rerank: `POST /rerank`, the Agents for Bedrock Runtime's route.

The request names queries and sources; the answer ranks the sources. The mock ranks them in
the order they were given, with scores that fall from the top, as many as the configuration's
`numberOfResults` asks for. The answer reports no usage: a rerank is billed by search
units, which a test sets for the request log to keep.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, ClassVar

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_runtime import http

TOP_SCORE = 0.99
"""The score of the first result; each next one is a share of the one before."""


class BedrockRerankRequest(RequestDescription):
    """A rerank request: the documents it was given, as it gave them."""

    documents: tuple[dict[str, Any], ...] = ()
    top_n: int = 0
    """How many results to answer; 0 for all of them."""


def describe(protocol: str, operation: str, body: dict[str, Any]) -> BedrockRerankRequest:
    """A rerank request. A marker may sit in a query's text, or in the last of the sources."""
    sources = [source for source in body.get("sources") or [] if isinstance(source, Mapping)]
    documents = tuple(
        source["inlineDocumentSource"]
        for source in sources
        if isinstance(source.get("inlineDocumentSource"), dict)
    )
    configuration = body.get("rerankingConfiguration")
    bedrock = (
        configuration.get("bedrockRerankingConfiguration")
        if isinstance(configuration, Mapping)
        else None
    )
    count = (
        # `numberOfRerankedResults` is how an earlier service model spelled it.
        bedrock.get("numberOfResults") or bedrock.get("numberOfRerankedResults")
        if isinstance(bedrock, Mapping)
        else None
    )
    return BedrockRerankRequest(
        protocol=protocol,
        operation=operation,
        documents=documents,
        top_n=count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0,
        body_markers=(body.get("queries"), documents[-1] if documents else None),
    )


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A rerank answer: the sources in the order given, the best first, each with its score."""
    request = plan.request
    assert isinstance(request, BedrockRerankRequest)
    count = min(request.top_n, len(request.documents)) if request.top_n else len(request.documents)
    return {
        "results": [
            {
                "document": request.documents[index],
                "index": index,
                "relevanceScore": round(TOP_SCORE ** (index + 1), 8),
            }
            for index in range(count)
        ]
    }


class BedrockRerankCodec(Codec):
    """Bedrock's Rerank: a JSON answer in the service's shape, never a stream."""

    name: ClassVar[str] = "bedrock_rerank"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = ()

    def routes(self) -> tuple[Route, ...]:
        return (Route("POST", "/rerank", "rerank"),)

    def parse(self, request: IncomingRequest) -> RequestDescription:
        http.require_sigv4(request)
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return describe(self.name, request.operation, body)

    def encode(self, plan: ResponsePlan) -> Response:
        return Response(
            status=200,
            headers=(
                ("content-type", "application/json"),
                *http.response_headers(http.request_id_of(plan.id)),
            ),
            body=jsonio.dumps(body_of(plan)).encode(),
        )

    def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        """Rerank has no stream, so a rerank request is never a streaming one."""
        raise NotImplementedError("Rerank does not stream")

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return ()

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        raise NotImplementedError("Rerank does not stream")

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return http.error_response(kind, message, status, retry_after)
