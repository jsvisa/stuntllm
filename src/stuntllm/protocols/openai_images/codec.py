"""OpenAI Images: `/v1/images/generations` and `/v1/images/edits`.

An answer carries fixed files, the same for every request. A GPT image model reports a token
usage and can stream partial images; the older models answer a URL, which the mock serves
from its own `file` route.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import ClassVar

from stuntllm.core import bodies
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, StopReason
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import errors, http, images
from stuntllm.transports import sse


class OpenAIImagesCodec(Codec):
    """OpenAI's Images API: JSON answers carrying base64, or naming a URL; a multipart edit."""

    name: ClassVar[str] = "openai_images"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = (
        *http.RATE_LIMIT_NAMES,
        *images.IMAGES_NAMES,
    )

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/images/generations", "generations"),
            Route("POST", "/v1/images/edits", "edits"),
            Route("GET", images.FILE_ROUTE, "file"),
        )

    def names_model(self, request: IncomingRequest) -> bool:
        return request.operation != "file"

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "file":
            return images.file_description(self.name, request.operation, request.params["file"])
        host = request.header("host") or ""
        if request.operation == "generations":
            body = request.json
            if body is None:
                raise RefusedError(
                    ErrorKind.INVALID_REQUEST, "the request body must be a JSON object"
                )
            return images.generations_description(self.name, request.operation, body, host)
        form = bodies.read_form(request.body, request.header("content-type"))
        if form is None:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "the request body must be a multipart form"
            )
        return images.edits_description(self.name, request.operation, form, host)

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if request.operation == "file" and isinstance(request, images.ImagesRequest):
            return self._file(request.asked)
        if plan.stop is StopReason.CONTENT_FILTER:
            # An image answer has no stop reason to say it with: it is an error instead.
            return self.error(ErrorKind.CONTENT_FILTER, plan.directive.error_message or None)
        return json_response(images.body_of(plan), images.response_headers(plan.id))

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for event in images.events_of(plan):
            yield sse.frame(event)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return images.stream_headers(plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.frame(errors.error_body(kind))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return images.error_response(kind, message, status, retry_after)

    def _file(self, name: str) -> Response:
        """The picture a `url` answer named; an unknown name is the API's own bad request."""
        found = images.file_of(name)
        if found is None:
            return images.error_response(
                ErrorKind.INVALID_REQUEST, f"there is no image file named {name!r}"
            )
        return Response(
            status=200,
            headers=(("content-type", found.content_type),),
            body=found.data,
        )
