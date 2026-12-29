"""OpenAI Audio: `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`.

Speech answers a sound, whole or arriving as it is made. A transcription or a translation
reads a sound uploaded as a multipart form and answers the scripted text in the format the
request asks for, as one body or as a stream of events.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import ClassVar

from stuntllm.core import bodies
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, StopReason, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_compat import audio, errors, http
from stuntllm.transports import sse


class OpenAIAudioCodec(Codec):
    """OpenAI's Audio API: a sound for text, text for a sound, as a body or as events."""

    name: ClassVar[str] = "openai_audio"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = http.RATE_LIMIT_NAMES

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/audio/speech", "speech"),
            Route("POST", "/v1/audio/transcriptions", "transcriptions"),
            Route("POST", "/v1/audio/translations", "translations"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "speech":
            body = request.json
            if body is None:
                raise RefusedError(
                    ErrorKind.INVALID_REQUEST, "the request body must be a JSON object"
                )
            return audio.speech_description(self.name, request.operation, body)
        form = bodies.read_form(request.body, request.header("content-type"))
        sound = form.file("file") if form is not None else None
        if form is None or sound is None or not sound.data:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "the request must be a multipart form carrying a file"
            )
        return audio.transcription_description(self.name, request.operation, form)

    def encode(self, plan: ResponsePlan) -> Response:
        if plan.stop is StopReason.CONTENT_FILTER:
            # An audio answer has no stop reason to say it with: it is an error instead.
            return self.error(ErrorKind.CONTENT_FILTER, plan.directive.error_message or None)
        if plan.request.operation == "speech":
            return audio.speech_response(plan)
        return audio.transcript_response(plan)

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        if plan.request.operation == "speech":
            if audio.as_events(plan):
                for event in audio.speech_events(plan):
                    yield audio.frame(event)
            else:
                for chunk in audio.speech_chunks(plan):
                    yield chunk
            return
        for event in audio.transcript_events(plan):
            yield audio.frame(event)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        if plan.request.operation == "speech":
            return audio.speech_headers(plan)
        return http.stream_headers(plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.frame(errors.error_body(kind))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return audio.error_response(kind, message, status, retry_after, request_id=token_hex())
