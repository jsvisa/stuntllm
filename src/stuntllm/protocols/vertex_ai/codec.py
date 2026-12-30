"""Vertex AI: `generateContent` and its sibling methods on a project's publishers' models, and
Claude through `rawPredict`.

Vertex AI serves Google's models under `/v1/projects/{project}/locations/{location}/publishers/
{publisher}/models/{model}:generateContent`: the same body and the same answer as the Gemini
API, which `gemini_compat` holds. What is its own is the path, and `predict`, which its text
embeddings models answer instead of `embedContent`.

It also serves Anthropic's models, on the same path shape under the `anthropic` publisher, with
a method of their own: `:rawPredict`, and `:streamRawPredict` for a stream. The body is
Anthropic's Messages request, with the model in the path and an `anthropic_version` in the body
(`vertex-2023-10-16`), and the answer is Anthropic's, which `anthropic_compat.message` builds
(https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/use-claude,
https://platform.anthropic.com/docs/en/build-with-claude/claude-on-vertex-ai). Its errors are
Anthropic's too, but those the platform answers itself (`PLATFORM_ERRORS`). The model's id
is what the path carries, `claude-sonnet-4-5@default` as a client writes it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers, message
from stuntllm.protocols.anthropic_compat.request import describe
from stuntllm.protocols.base import (
    IncomingRequest,
    Operation,
    RefusedError,
    Route,
    json_response,
)
from stuntllm.protocols.gemini_compat.codec import GoogleCodec
from stuntllm.protocols.gemini_compat.request import METHODS
from stuntllm.specs import anthropic_messages as messages_spec
from stuntllm.specs import gemini_generate as generate_spec
from stuntllm.transports import sse

VERSIONS = ("v1", "v1beta1", "v1beta")
"""The API versions the routes of this codec sit under; the SDKs ask for `v1beta1` by default."""

PUBLISHERS = "/projects/{project}/locations/{location}/publishers/{publisher}/models/{resource}"
"""A model of a publisher, in a project and a location: the global endpoint's path."""

ENDPOINT_PUBLISHERS = "/publishers/{publisher}/models/{resource}"
"""The same on a location's own endpoint, where the path needs no project or location."""

CLAUDE = "anthropic"
"""The publisher Claude is served under."""

RAW_PREDICT = "rawPredict"
STREAM_RAW_PREDICT = "streamRawPredict"
CLAUDE_OPERATIONS: dict[str, str] = {
    RAW_PREDICT: "raw_predict",
    STREAM_RAW_PREDICT: "stream_raw_predict",
}
"""The methods Claude is served by, and what each is called in a request description."""

PLATFORM_ERRORS = frozenset({ErrorKind.UNAUTHORIZED, ErrorKind.RATE_LIMIT})
"""The errors of Claude's methods that Google's platform answers, in Google's envelope: it checks
the credential and it enforces the quotas
(https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/quotas,
and the errors of https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/api-errors).
Every other error is taken to be the model's, in Anthropic's envelope. INFERRED, both: neither
vendor publishes the body of an error of these methods."""


def claude_method(request: IncomingRequest) -> str | None:
    """The method of Claude's that a request on this codec's path calls, or None when it
    calls none. Every other request is read as it always was: a publisher's other methods
    are Gemini's here, whatever the publisher."""
    if request.params.get("publisher") != CLAUDE:
        return None
    method = request.params.get("resource", "").rpartition(":")[2]
    return method if method in CLAUDE_OPERATIONS else None


class VertexAICodec(GoogleCodec):
    """Vertex AI: `generateContent`, `streamGenerateContent`, `countTokens`, embeddings,
    `predict`, and Claude through `rawPredict`."""

    name: ClassVar[str] = "vertex_ai"
    methods: ClassVar[tuple[str, ...]] = METHODS

    def request_spec(self) -> Callable[[object], list[str]]:
        return generate_spec.validate_vertex

    def routes(self) -> tuple[Route, ...]:
        return tuple(
            Route("POST", f"/{version}{path}", "vertex")
            for version in VERSIONS
            for path in (PUBLISHERS, ENDPOINT_PUBLISHERS)
        )

    def operations(self) -> tuple[Operation, ...]:
        """Google's methods, and Claude's two."""
        claude = tuple(
            Operation(name, self.routes(), {"publisher": CLAUDE, "resource": f"model:{method}"})
            for method, name in CLAUDE_OPERATIONS.items()
        )
        return (*super().operations(), *claude)

    def operation_of(self, request: IncomingRequest) -> str:
        method = claude_method(request)
        return CLAUDE_OPERATIONS[method] if method is not None else super().operation_of(request)

    def parse(self, request: IncomingRequest) -> RequestDescription:
        method = claude_method(request)
        return self._claude(request, method) if method is not None else super().parse(request)

    def _claude(self, request: IncomingRequest, method: str) -> RequestDescription:
        """A Messages request that came on Claude's method: read as Messages reads one, the
        model taken from the path."""
        model = request.params.get("resource", "").rpartition(":")[0]
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return describe(
            self.name,
            CLAUDE_OPERATIONS[method],
            model,
            body,
            stream=method == STREAM_RAW_PREDICT,
        )

    def spec_of(self, request: IncomingRequest) -> Any:
        if claude_method(request) is not None:
            # The Messages request with an `anthropic_version` in front, and no `model`.
            return messages_spec.validate_vertex
        return super().spec_of(request)

    def takes_objects(self, request: RequestDescription) -> bool:
        if request.operation in CLAUDE_OPERATIONS.values():
            return not request.stream
        return super().takes_objects(request)

    def encode(self, plan: ResponsePlan) -> Response:
        if plan.request.operation in CLAUDE_OPERATIONS.values():
            return json_response(message.message(plan), self._claude_headers(plan))
        return super().encode(plan)

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        if plan.request.operation in CLAUDE_OPERATIONS.values():
            for name, data in message.events(plan):
                yield sse.named(name, data)
            return
        async for frame in super().stream(plan):
            yield frame

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        if plan.request.operation in CLAUDE_OPERATIONS.values():
            return [
                ("content-type", sse.CONTENT_TYPE),
                *sse.STREAM_HEADERS,
                *self._claude_headers(plan),
            ]
        return super().stream_headers(plan)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        if plan.request.operation in CLAUDE_OPERATIONS.values():
            return sse.named("error", message.error_body(kind))
        return super().stream_error(plan, kind, after)

    def failed(self, plan: ResponsePlan, retry_after: int | None) -> Response:
        """On Claude's methods an error of the model's side is Anthropic's, and one that
        Google's platform answers itself, before the model, is Google's."""
        kind = plan.error
        if plan.request.operation in CLAUDE_OPERATIONS.values() and kind not in PLATFORM_ERRORS:
            assert kind is not None
            return self._claude_error(kind, plan.error_message, plan.error_status)
        return super().failed(plan, retry_after)

    def refuses(
        self, request: IncomingRequest, kind: ErrorKind, message: str | None = None
    ) -> Response:
        if claude_method(request) is not None:
            return self._claude_error(kind, message)
        return super().refuses(request, kind, message)

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        if claude_method(request) is not None:
            return answers.missing(f"model: {model}", request_id=token_hex())
        return super().model_not_found(request, model)

    def _claude_headers(self, plan: ResponsePlan) -> list[tuple[str, str]]:
        return self._request_id(plan.id)

    def _request_id(self, plan_id: str) -> list[tuple[str, str]]:
        return [("request-id", f"req_{plan_id}")]

    def _claude_error(
        self, kind: ErrorKind, text: str | None, status: int | None = None
    ) -> Response:
        default_status, _ = message.ERRORS[kind]
        return json_response(
            message.error_body(kind, text),
            self._request_id(token_hex()),
            default_status if status is None else status,
        )

    def _missing_model(self, request: IncomingRequest, model: str) -> str:
        """Vertex AI names the publisher model's whole resource."""
        publishers = f"publishers/{request.params.get('publisher', '')}/models/{model}"
        if "project" in request.params:
            place = f"projects/{request.params['project']}/locations/{request.params['location']}/"
            publishers = place + publishers
        return (
            f"Publisher Model `{publishers}` was not found or your project does not have "
            "access to it."
        )
