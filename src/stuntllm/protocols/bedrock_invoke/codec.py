"""Amazon Bedrock InvokeModel: `/model/{modelId}/invoke` and `invoke-with-response-stream`.

The body is Anthropic's Messages body: the Messages shape lives in `anthropic_compat`, and this
codec wraps it in Bedrock's routes, headers and error format. A stream sends each Messages
event as one `chunk` of an AWS event stream, its JSON in the chunk's `bytes`.

InvokeModel serves other families of models on the same routes, each with a body of its own:
the model's id says which, and `bedrock_runtime.families` names the module that serves it.
Those families answer in one body and never as a stream.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, StopReason
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import message
from stuntllm.protocols.anthropic_compat.request import describe
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_runtime import families, http
from stuntllm.specs import anthropic_messages as messages_spec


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

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        """The Messages body's schema, for Claude: another family's body has none here."""
        if families.family_of(request.params.get("modelId", "")) is not None:
            return None

        def validate(body: object) -> list[str]:
            # A signature is asked for before the body is read, as AWS does.
            http.require_sigv4(request)
            return messages_spec.validate_invoke(body)

        return validate

    def parse(self, request: IncomingRequest) -> RequestDescription:
        http.require_sigv4(request)
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        model = request.params.get("modelId", "")
        stream = request.operation == "invoke_stream"
        family = families.family_of(model)
        if family is not None:
            if stream:
                raise RefusedError(
                    ErrorKind.INVALID_REQUEST,
                    f"{model} is invoked without a response stream",
                )
            return family.describe(self.name, request.operation, model, body)
        return describe(self.name, request.operation, model, body, stream=stream)

    def takes_objects(self, request: RequestDescription) -> bool:
        return request.operation == "invoke" and families.family_of(request.model) is None

    def encode(self, plan: ResponsePlan) -> Response:
        headers = (
            ("content-type", "application/json"),
            *http.response_headers(http.request_id_of(plan.id)),
        )
        family = families.family_of(plan.request.model)
        if family is not None:
            model = plan.request.model
            if families.answers_images(model) and plan.stop is StopReason.CONTENT_FILTER:
                # An image answer has no stop reason to say it was filtered with: it is an error.
                return self.error(ErrorKind.CONTENT_FILTER, plan.directive.error_message or None)
            return Response(
                status=200, headers=headers, body=jsonio.dumps(family.body_of(plan)).encode()
            )
        body = message.message(plan)
        return Response(status=200, headers=headers, body=jsonio.dumps(body).encode())

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        # Only the Messages family streams; another family was refused when it was read.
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

    def not_found(self, message: str) -> Response:
        return http.not_found_response(message)

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        return http.missing_model_response()
