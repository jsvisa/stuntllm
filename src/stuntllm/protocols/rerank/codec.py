"""Rerank, Cohere's shape: `/v1/rerank` and `/v2/rerank`.

A rerank request names a query and documents; the answer ranks the documents. The mock ranks
them in the order they were given, with scores that fall from the top, as many of them as the
request's `top_n` asks for. What is scripted is what such an answer is billed by: a test sets
`search_units`, and the token counts if it wants them reported.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Annotated, Any, ClassVar, Final

from pydantic import Field

from stuntllm.core.directives import strings_of
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response

DOCUMENTS_PER_UNIT: Final = 100
"""How many documents one search unit reranks."""

TOP_SCORE: Final = 0.99
"""The score of the first result; each next one is a share of the one before."""


def score_at(rank: int) -> float:
    """The relevance score of the result at `rank`, the first being 0."""
    return round(TOP_SCORE ** (rank + 1), 8)


ERRORS: Final[dict[ErrorKind, tuple[int, str]]] = {
    ErrorKind.INVALID_REQUEST: (400, "invalid request"),
    ErrorKind.UNAUTHORIZED: (401, "no api key supplied"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "invalid request: too many tokens"),
    ErrorKind.RATE_LIMIT: (429, "rate limit exceeded"),
    ErrorKind.SERVER_ERROR: (500, "internal server error"),
    ErrorKind.OVERLOADED: (503, "service unavailable"),
}
"""`(status, what the message starts with)` of each error kind: an error here is a message."""


class RerankRequest(RequestDescription):
    """A rerank request: its documents, and how many of them to rank."""

    documents: tuple[str, ...] = ()
    top_n: Annotated[int, Field(ge=0)] = 0
    """How many results to answer; 0 for all of them."""
    return_documents: bool = False
    version: int = 2
    """1 for `/v1/rerank`, 2 for `/v2/rerank`: the two answer different metadata."""


def describe(protocol: str, operation: str, body: dict[str, Any]) -> RerankRequest:
    """A rerank request. A marker may sit in the query, or in the last of the documents."""
    raw = body.get("documents")
    documents = tuple(_text_of(item) for item in raw) if isinstance(raw, list) else ()
    top_n = body.get("top_n")
    version = 1 if operation == "rerank_v1" else 2
    model = body.get("model")
    return RerankRequest(
        protocol=protocol,
        operation=operation,
        model=model if isinstance(model, str) else "",
        documents=documents,
        top_n=top_n if isinstance(top_n, int) and not isinstance(top_n, bool) and top_n > 0 else 0,
        # Only the v1 API returns the documents it ranked.
        return_documents=version == 1 and body.get("return_documents") is True,
        version=version,
        body_markers=_markers_of((body.get("query"), _last_of(raw))),
    )


def _text_of(item: object) -> str:
    if isinstance(item, str):
        return item
    return item.get("text", "") if isinstance(item, dict) else ""


def _last_of(documents: object) -> str | None:
    if not isinstance(documents, list):
        return None
    texts = [text for text in (_text_of(item) for item in documents) if text]
    return texts[-1] if texts else None


def _markers_of(places: tuple[object, ...]) -> tuple[Any, ...]:
    return tuple(place for place in places if any(strings_of(place)))


def results_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The ranking: the documents in the order given, the best first, as many as asked for."""
    request = plan.request
    assert isinstance(request, RerankRequest)
    count = min(request.top_n, len(request.documents)) if request.top_n else len(request.documents)
    results: list[dict[str, Any]] = []
    for index in range(count):
        result: dict[str, Any] = {"index": index, "relevance_score": score_at(index)}
        if request.return_documents:
            result["document"] = {"text": request.documents[index]}
        results.append(result)
    return results


def units_of(plan: ResponsePlan) -> int:
    """The search units the answer is billed in: what the test set, else one per 100 documents."""
    if plan.usage.search_units:
        return plan.usage.search_units
    request = plan.request
    count = len(request.documents) if isinstance(request, RerankRequest) else 1
    return max(1, -(-count // DOCUMENTS_PER_UNIT))


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A rerank answer: its results, and what it is billed in."""
    request = plan.request
    assert isinstance(request, RerankRequest)
    billed: dict[str, int] = {
        "search_units": units_of(plan),
        "classifications": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    meta: dict[str, Any] = {"billed_units": billed}
    if request.version == 1:
        meta = {
            "api_version": {"version": "1", "is_experimental": False},
            **meta,
        }
    else:
        meta = {
            "api_version": {"version": "2", "is_deprecated": False, "is_experimental": False},
            **meta,
            "tokens": {
                "input_tokens": plan.usage.input_tokens,
                "output_tokens": plan.usage.output_tokens,
            },
        }
    return {
        "id": plan.id,
        "results": results_of(plan),
        "meta": meta,
    }


class RerankCodec(Codec):
    """Rerank in Cohere's shape: one JSON answer, never a stream."""

    name: ClassVar[str] = "rerank"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = ()

    def routes(self) -> tuple[Route, ...]:
        return (Route("POST", "/v1/rerank", "rerank_v1"), Route("POST", "/v2/rerank", "rerank"))

    def parse(self, request: IncomingRequest) -> RequestDescription:
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return describe(self.name, request.operation, body)

    def encode(self, plan: ResponsePlan) -> Response:
        return json_response(body_of(plan), (("x-request-id", plan.id),))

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
        default_status, opening = ERRORS[kind]
        headers = [("x-request-id", token_hex())]
        if kind is ErrorKind.RATE_LIMIT:
            headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
        if kind is ErrorKind.OVERLOADED:
            # A test may name Anthropic's 529; Cohere answers an overload with 503.
            status = None
        return json_response(
            {"message": message or opening}, headers, default_status if status is None else status
        )
