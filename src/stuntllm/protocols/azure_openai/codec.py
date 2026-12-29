"""Azure OpenAI: OpenAI's bodies on deployment paths, with `api-version`.

Azure OpenAI serves OpenAI's bodies under `/openai/deployments/{deployment}/…`, names the model
by the deployment in the path, and wants an `api-version` in the query. Its v1 API takes the
same bodies under `/openai/v1/…` with the model in the body. So this codec reads and writes
everything through `openai_compat`, and adds what is Azure's own (`shape`): the content filter
results of a chat completion, its error codes and its headers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar, Final

from stuntllm.core import bodies
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, StopReason, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.azure_openai import shape
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import (
    audio,
    chat,
    embeddings,
    http,
    images,
    responses,
)
from stuntllm.protocols.openai_compat.request import (
    chat_description,
    embeddings_description,
    responses_description,
)
from stuntllm.specs import openai_chat as chat_spec
from stuntllm.specs import openai_embeddings as embeddings_spec
from stuntllm.specs import openai_responses as responses_spec
from stuntllm.transports import sse

PATHS: Final[dict[str, str]] = {
    "chat": "chat/completions",
    "responses": "responses",
    "embeddings": "embeddings",
    "generations": "images/generations",
    "edits": "images/edits",
    "speech": "audio/speech",
    "transcriptions": "audio/transcriptions",
    "translations": "audio/translations",
}
"""What follows the deployment or the `v1` segment, for each operation."""

FORMS: Final[tuple[str, ...]] = ("edits", "transcriptions", "translations")
"""The operations whose body is a multipart form rather than JSON."""

WITHOUT_STOP_REASON: Final[tuple[str, ...]] = (
    "embeddings",
    "generations",
    "edits",
    "speech",
    "transcriptions",
    "translations",
)
"""The answers that have no stop reason to say a content filter with."""

MISSING_API_VERSION = (
    "The query parameter 'api-version' is required for all requests to Azure OpenAI."
)


class AzureOpenAICodec(Codec):
    """Azure OpenAI: OpenAI's bodies on its paths, with its filter results, errors and headers."""

    name: ClassVar[str] = "azure_openai"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = (
        *http.RATE_LIMIT_NAMES,
        *images.IMAGES_NAMES,
    )

    def routes(self) -> tuple[Route, ...]:
        return (
            *(
                Route("POST", f"/openai/deployments/{{deployment}}/{tail}", operation)
                for operation, tail in PATHS.items()
            ),
            *(Route("POST", f"/openai/v1/{tail}", operation) for operation, tail in PATHS.items()),
            # What the official SDK asks when it is given an endpoint and no deployment.
            Route("POST", "/openai/responses", "responses"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if not any(name == "api-version" and value.strip() for name, value in request.query):
            raise RefusedError(ErrorKind.INVALID_REQUEST, MISSING_API_VERSION)
        deployment = request.params.get("deployment", "")
        operation = request.operation
        host = request.header("host") or ""
        if operation in FORMS:
            form = _form_of(request)
            if operation == "edits":
                return images.edits_description(
                    self.name, operation, _named(form, deployment), host
                )
            sound = form.file("file")
            if sound is None or not sound.data:
                raise RefusedError(
                    ErrorKind.INVALID_REQUEST,
                    "the request must be a multipart form carrying a file",
                )
            return audio.transcription_description(self.name, operation, _named(form, deployment))
        body = _named_json(_json_of(request), deployment)
        if operation == "generations":
            return images.generations_description(self.name, operation, body, host)
        if operation == "speech":
            return audio.speech_description(self.name, operation, body)
        if operation == "embeddings":
            return embeddings_description(self.name, operation, body)
        if operation == "responses":
            return responses_description(self.name, operation, body)
        return chat_description(self.name, operation, body)

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        """Azure's chat, Responses and Embeddings bodies are OpenAI's; a chat or an embeddings
        body may leave out the `model` the deployment names, and the Responses spec requires
        none."""
        if request.operation == "responses":
            return responses_spec.validate
        if request.operation == "embeddings":
            return embeddings_spec.validate_azure
        return chat_spec.validate_azure if request.operation == "chat" else None

    def encode(self, plan: ResponsePlan) -> Response:
        if plan.stop is StopReason.CONTENT_FILTER and plan.request.operation in WITHOUT_STOP_REASON:
            # An image or an audio answer has no stop reason to say it with: it is an error.
            return self.error(ErrorKind.CONTENT_FILTER, plan.directive.error_message or None)
        return shape.with_azure_headers(_body_of(plan), plan.id)

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        operation = plan.request.operation
        if operation == "chat":
            for chunk in chat.chunks(plan):
                yield sse.frame(shape.chunk_of(chunk, plan))
            yield sse.DONE
        elif operation == "responses":
            for event in responses.events(plan):
                yield responses.frame(event)
        elif operation == "speech":
            if audio.as_events(plan):
                for event in audio.speech_events(plan):
                    yield audio.frame(event)
            else:
                for piece in audio.speech_chunks(plan):
                    yield piece
        else:
            for event in audio.transcript_events(plan):
                yield audio.frame(event)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        if plan.request.operation == "speech":
            return shape.headers_of(audio.speech_headers(plan), plan.id)
        return shape.headers_of(http.stream_headers(plan.id), plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.frame(shape.error_body(kind))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        request_id = token_hex()
        sent = shape.headers_of(http.response_headers(request_id), request_id)
        if kind is ErrorKind.RATE_LIMIT:
            sent = http.rate_limited(sent, retry_after if retry_after is not None else 1)
        # A test may name another provider's status; Azure answers an overload with 503.
        sent_status = None if kind is ErrorKind.OVERLOADED else status
        body = shape.error_body(kind, message)
        if message == MISSING_API_VERSION:
            # A request that names no API version has an error code of its own.
            body["error"]["code"] = shape.MISSING_API_VERSION_CODE
        sent = [*shape.error_headers(kind, body["error"]["code"]), *sent]
        return json_response(
            body, sent, sent_status if sent_status is not None else shape.ERRORS[kind][0]
        )

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        request_id = token_hex()
        return shape.missing_deployment(
            model, headers=shape.headers_of(http.response_headers(request_id), request_id)
        )


def _body_of(plan: ResponsePlan) -> Response:
    """The OpenAI body of the plan, in the shape of its operation."""
    operation = plan.request.operation
    headers = http.response_headers(plan.id)
    if operation == "chat":
        return json_response(shape.completion_of(chat.completion(plan), plan), headers)
    if operation == "responses":
        body = responses.response_object(plan, responses.STATUSES[plan.stop])
        return json_response(body, headers)
    if operation == "embeddings":
        listed = embeddings.embedding_response(plan)
        return Response(status=listed.status, headers=(*listed.headers, *headers), body=listed.body)
    if operation in ("generations", "edits"):
        return json_response(images.body_of(plan), images.response_headers(plan.id))
    if operation == "speech":
        return audio.speech_response(plan)
    return audio.transcript_response(plan)


def _json_of(request: IncomingRequest) -> dict[str, Any]:
    body = request.json
    if body is None:
        raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
    return body


def _named_json(body: dict[str, Any], deployment: str) -> dict[str, Any]:
    """The body with the deployment named as its model, when the request named none."""
    return {**body, "model": body.get("model") or deployment}


def _form_of(request: IncomingRequest) -> bodies.Form:
    form = bodies.read_form(request.body, request.header("content-type"))
    if form is None:
        raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a multipart form")
    return form


def _named(form: bodies.Form, deployment: str) -> bodies.Form:
    """The form with the deployment named as its model, when the request named none."""
    if form.value("model"):
        return form
    return bodies.Form((("model", deployment), *form.fields), form.files)
