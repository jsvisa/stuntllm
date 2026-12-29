"""What the Gemini API and Vertex AI share as codecs: every method, read and written alike.

The two APIs put the same methods on different paths, and only Vertex AI serves `predict`.
Each of them is a codec of a few lines around this class (`protocols.gemini` and
`protocols.vertex_ai`), naming its routes and the methods it serves. This is a library
class: no instance of it is registered.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar, Final

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.response import Response
from stuntllm.protocols.base import (
    Codec,
    IncomingRequest,
    Operation,
    RefusedError,
    json_response,
)
from stuntllm.protocols.gemini_compat import embeddings, http, response
from stuntllm.protocols.gemini_compat.embeddings import (
    batch_description,
    embed_description,
    predict_description,
)
from stuntllm.protocols.gemini_compat.request import (
    BATCH_EMBED,
    COUNT_TOKENS,
    EMBED,
    GENERATE,
    METHODS,
    PREDICT,
    STREAM,
    GenerateContentRequest,
    count_description,
    generate_description,
    target_of,
)
from stuntllm.specs import gemini_generate as generate_spec
from stuntllm.transports import sse

OPERATIONS: Final[dict[str, str]] = {
    GENERATE: "generate",
    STREAM: "stream",
    COUNT_TOKENS: "count_tokens",
    EMBED: "embed",
    BATCH_EMBED: "batch_embed",
    PREDICT: "predict",
}
"""What each method is called in the request log and in a request description."""


class GoogleCodec(Codec):
    """The `generateContent` family of methods, as both of Google's APIs serve them."""

    name: ClassVar[str] = ""
    methods: ClassVar[tuple[str, ...]] = METHODS
    """The methods this API serves on a model."""
    parameter: ClassVar[str] = "resource"
    """The path parameter that holds a model's name and the method called on it."""

    def operations(self) -> tuple[Operation, ...]:
        """One for each method on a model: the routes all take every method."""
        routes = self.routes()
        return tuple(
            Operation(OPERATIONS[method], routes, {self.parameter: f"model:{method}"})
            for method in self.methods
        )

    def operation_of(self, request: IncomingRequest) -> str:
        target = target_of(request.params.get(self.parameter, ""))
        if target is None or target.method not in self.methods:
            return request.operation
        return OPERATIONS[target.method]

    def request_spec(self) -> Callable[[object], list[str]]:
        """The schema a `generateContent` body is held to: the Gemini API's here."""
        return generate_spec.validate

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        """The GenerateContentRequest schema, on the two methods that carry one."""
        target = target_of(request.params.get(self.parameter, ""))
        if target is not None and target.method in (GENERATE, STREAM):
            return self.request_spec()
        return None

    def parse(self, request: IncomingRequest) -> RequestDescription:
        target = target_of(request.params.get(self.parameter, ""))
        if target is None or target.method not in self.methods:
            raise RefusedError(ErrorKind.INVALID_REQUEST, self._unknown(request))
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        protocol = self.name
        operation = OPERATIONS[target.method]
        model = target.model
        if target.method == GENERATE:
            return generate_description(protocol, operation, model, body)
        if target.method == STREAM:
            return generate_description(
                protocol, operation, model, body, stream=True, as_array=not _wants_events(request)
            )
        if target.method == COUNT_TOKENS:
            return count_description(protocol, operation, model, body)
        if target.method == EMBED:
            return embed_description(protocol, operation, model, body)
        if target.method == BATCH_EMBED:
            return batch_description(protocol, operation, model, body)
        return predict_description(protocol, operation, model, body)

    def _unknown(self, request: IncomingRequest) -> str:
        """Why the path is refused: the method belongs to the other API, or to nothing."""
        called = request.params.get(self.parameter, "")
        method = called.rpartition(":")[2]
        if method == PREDICT and PREDICT not in self.methods:
            return "predict is a method of Vertex AI, not of the Gemini API"
        return (
            f"{called} does not name a method this mock serves: "
            f"{', '.join(self.methods)}, each after a model's name and a colon"
        )

    def takes_objects(self, request: RequestDescription) -> bool:
        return request.operation in (OPERATIONS[GENERATE], OPERATIONS[STREAM])

    def encode(self, plan: ResponsePlan) -> Response:
        return json_response(self._body_of(plan), http.response_headers())

    def _body_of(self, plan: ResponsePlan) -> dict[str, Any]:
        operation = plan.request.operation
        if operation == "count_tokens":
            return response.count_tokens_body(plan)
        if operation == "embed":
            return embeddings.embedding_body(plan)
        if operation == "batch_embed":
            return embeddings.batch_body(plan)
        if operation == "predict":
            return embeddings.predict_body(plan)
        return response.body_of(plan)

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        chunks = response.chunks_of(plan)
        if _as_array(plan):
            # Without `alt=sse` a stream is one JSON array, written as it is made.
            yield b"["
            for number, chunk in enumerate(chunks):
                yield (b"," if number else b"") + jsonio.dumps(chunk).encode()
            yield b"]"
        else:
            for chunk in chunks:
                yield sse.frame(chunk)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return http.stream_headers(_as_array(plan))

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        """The error a stream turns into. In an array the error closes the array as its last
        item, so what was sent still reads as JSON."""
        error = response.error_chunk(kind)
        if _as_array(plan):
            return b"," + jsonio.dumps(error).encode() + b"]"
        return sse.frame(error)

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
        return http.not_found_response(self._missing_model(request, model))

    def _missing_model(self, request: IncomingRequest, model: str) -> str:
        """What the 404 says of a model the provider does not serve. Each API words it its
        own way, so each codec says it."""
        raise NotImplementedError


def _wants_events(request: IncomingRequest) -> bool:
    """Whether `streamGenerateContent` asked for server-sent events with `alt=sse`."""
    return any(name == "alt" and value == "sse" for name, value in request.query)


def _as_array(plan: ResponsePlan) -> bool:
    request = plan.request
    return isinstance(request, GenerateContentRequest) and request.as_array
