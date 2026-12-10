"""OpenAI's Audio API: speech, transcription and translation, built from a response plan.

- Speech (`/audio/speech`) answers a sound: a fixed file of the format the request names. With
  a `stream_format` the sound arrives as it is made, as chunks of audio or as events.
- Transcription and translation answer the scripted text in the format the request asks for:
  plain, JSON, the verbose JSON that reports segments and the audio's duration, or subtitles.
  A streamed transcription sends its text in events.

Azure OpenAI serves the same bodies, so its codec reads them from here.
"""

from __future__ import annotations

import base64
import struct
from collections.abc import Mapping
from typing import Annotated, Any, Final
from zlib import crc32

from pydantic import Field

from stuntllm.core import bodies
from stuntllm.core.bodies import Form
from stuntllm.core.directives import strings_of
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, pieces
from stuntllm.core.response import Response
from stuntllm.protocols.base import json_response
from stuntllm.protocols.openai_compat import errors, http
from stuntllm.transports import samples, sse
from stuntllm.transports.samples import Sample

TRANSCRIPT_FORMATS: Final[tuple[str, ...]] = ("json", "text", "srt", "vtt", "verbose_json")
"""What a transcription or a translation may be asked to answer in."""

AUDIO_CHUNK: Final = 960
"""How many bytes of a streamed sound go into one chunk: a whole number of samples and of
the three bytes a base64 character group carries, so the pieces join back into the file."""

RATE: Final = 24_000
"""The rate speech answers raw PCM at, 16 bits at a time."""

CONTENT_FILTER: Final[tuple[int, str, str | None, str | None]] = (
    400,
    "invalid_request_error",
    "content_filter",
    None,
)
"""An audio answer has no stop reason: a filtered one is an error."""

FILTERED_MESSAGE: Final = "The request was rejected by the safety system."

ERRORS: dict[ErrorKind, tuple[int, str, str | None, str | None]] = {
    **errors.ERRORS,
    ErrorKind.CONTENT_FILTER: CONTENT_FILTER,
}
"""`(status, type, code, param)` of each error kind as the Audio API reports it."""


class AudioRequest(RequestDescription):
    """An audio request: what is asked for, and what is known of the sound."""

    format: str = "json"
    """A transcription's `response_format`, or a speech answer's."""
    language: str = ""
    """The language a transcription was asked to hear, or that a translation answers in."""
    by_words: bool = False
    """The verbose JSON was asked for a timestamp per word."""
    duration: Annotated[float, Field(ge=0)] = 0.0
    """How long the uploaded sound is, when its bytes say; 0 when they do not."""
    events: bool = False
    """A streamed speech answer was asked for as events rather than as chunks of audio."""


def speech_description(protocol: str, operation: str, body: Mapping[str, Any]) -> AudioRequest:
    """A speech request. A marker may sit in the text to speak, or else in a `metadata` field."""
    streaming = body.get("stream_format")
    model = body.get("model")
    return AudioRequest(
        protocol=protocol,
        operation=operation,
        model=model if isinstance(model, str) and model else "tts-1",
        stream=streaming is not None,
        events=streaming == "sse",
        format=_format_of(body.get("response_format"), samples.AUDIO_FORMATS, "mp3"),
        body_markers=_markers_of((body.get("input"), body.get("metadata"))),
    )


def transcription_description(protocol: str, operation: str, form: Form) -> AudioRequest:
    """A transcription or a translation: a multipart form carrying the sound.

    A marker may sit in any of the form's fields, the `prompt` field being the natural one.
    """
    granularities = [
        value for key, value in form.fields if key.endswith("timestamp_granularities[]")
    ]
    model = form.value("model")
    return AudioRequest(
        protocol=protocol,
        operation=operation,
        model=model or "whisper-1",
        stream=(form.value("stream") or "").strip().lower() in ("true", "1"),
        format=_format_of(form.value("response_format"), TRANSCRIPT_FORMATS, "json"),
        language=form.value("language") or ("english" if operation == "translations" else ""),
        by_words="word" in granularities,
        duration=duration_of(form.file("file")),
        body_markers=_markers_of((dict(form.fields),)),
    )


def _format_of(asked: object, allowed: tuple[str, ...], default: str) -> str:
    return asked if isinstance(asked, str) and asked in allowed else default


def _markers_of(places: tuple[object, ...]) -> tuple[Any, ...]:
    return tuple(place for place in places if any(strings_of(place)))


def duration_of(upload: bodies.Upload | None) -> float:
    """How long an uploaded sound is, read from its bytes when they say.

    A WAV header gives it. Raw PCM is counted at speech's rate. A compressed sound says
    nothing here, so its length is 0 until the test sets `seconds`.
    """
    if upload is None:
        return 0.0
    data = upload.data
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return _wav_duration(data)
    kind = bodies.media_type_of(upload.content_type)
    if kind in ("audio/pcm", "audio/l16") or (
        kind in ("", bodies.DEFAULT_TYPE) and not bodies.sniff(data)
    ):
        return round(len(data) / 2 / RATE, 6)
    return 0.0


def _wav_duration(data: bytes) -> float:
    """A WAV's length from its `fmt ` and `data` chunks: the data over the byte rate."""
    at = 12
    byte_rate = 0
    size = 0
    while at + 8 <= len(data):
        name, length = struct.unpack_from("<4sI", data, at)
        if name == b"fmt " and at + 20 <= len(data):
            byte_rate = struct.unpack_from("<I", data, at + 16)[0]
        elif name == b"data":
            size = min(length, len(data) - at - 8)
        at += 8 + length + length % 2
    return round(size / byte_rate, 6) if byte_rate else 0.0


# --- speech ---


def _speech_sample(plan: ResponsePlan) -> Sample:
    request = plan.request
    return samples.audio(request.format if isinstance(request, AudioRequest) else "mp3")


def speech_response(plan: ResponsePlan) -> Response:
    """A whole sound: a fixed file of the format the request named."""
    sample = _speech_sample(plan)
    return Response(
        status=200,
        headers=(("content-type", sample.content_type), *http.response_headers(plan.id)),
        body=sample.data,
    )


def speech_chunks(plan: ResponsePlan) -> list[bytes]:
    """A sound arriving as it is made: the same file, in chunks."""
    data = _speech_sample(plan).data
    return [data[at : at + AUDIO_CHUNK] for at in range(0, len(data), AUDIO_CHUNK)]


def speech_events(plan: ResponsePlan) -> list[dict[str, Any]]:
    """A sound arriving as events, each carrying a piece of it as base64, then the whole."""
    carried = [base64.b64encode(chunk).decode() for chunk in speech_chunks(plan)]
    events: list[dict[str, Any]] = [
        {"type": "speech.audio.delta", "delta": piece} for piece in carried
    ]
    events.append({"type": "speech.audio.done", "audio": "".join(carried)})
    return events


def as_events(plan: ResponsePlan) -> bool:
    """Whether a streamed speech answer was asked for as events."""
    return isinstance(plan.request, AudioRequest) and plan.request.events


def speech_headers(plan: ResponsePlan) -> tuple[tuple[str, str], ...]:
    """The headers of a streamed sound: the audio's own type, on a body of no declared length."""
    if as_events(plan):
        return http.stream_headers(plan.id)
    return (("content-type", _speech_sample(plan).content_type), *http.response_headers(plan.id))


# --- transcription and translation ---


def seconds_of(plan: ResponsePlan) -> float:
    """How long the sound is said to be: what the test set, else what its bytes said."""
    if plan.usage.seconds:
        return float(plan.usage.seconds)
    request = plan.request
    return request.duration if isinstance(request, AudioRequest) else 0.0


def transcript_response(plan: ResponsePlan) -> Response:
    """A transcription or a translation, in the format the request asked for."""
    request = plan.request
    assert isinstance(request, AudioRequest)
    headers = http.response_headers(plan.id)
    if request.format == "verbose_json":
        return json_response(verbose_body(plan), headers)
    if request.format == "srt":
        return _text(_subtitle(plan, ","), "application/x-subrip; charset=utf-8", headers)
    if request.format == "vtt":
        return _text(_subtitle(plan, "."), "text/vtt; charset=utf-8", headers)
    if request.format == "json":
        return json_response({"text": plan.directive.text}, headers)
    return _text(plan.directive.text, "text/plain; charset=utf-8", headers)


def _text(text: str, content_type: str, headers: list[tuple[str, str]]) -> Response:
    return Response(
        status=200, headers=(("content-type", content_type), *headers), body=text.encode()
    )


def verbose_body(plan: ResponsePlan) -> dict[str, Any]:
    """The verbose JSON: the text, the language, how long the sound was, and its segments.

    The usage is there when the sound's length is known: it is what such an answer is
    billed by.
    """
    request = plan.request
    assert isinstance(request, AudioRequest)
    seconds = seconds_of(plan)
    translation = request.operation == "translations"
    body: dict[str, Any] = {
        "language": request.language or ("english" if translation else "en"),
        "duration": seconds,
        "text": plan.directive.text,
    }
    if not translation:
        body = {"task": "transcribe", **body}
    body["segments"] = [_segment(plan, 0.0, seconds)]
    if request.by_words:
        body["words"] = _words(plan, seconds)
    if not translation and seconds:
        body["usage"] = {"type": "duration", "seconds": seconds}
    return body


def _segment(plan: ResponsePlan, start: float, end: float) -> dict[str, Any]:
    return {
        "id": 0,
        "seek": int(start * 100),
        "start": start,
        "end": end,
        "text": plan.directive.text,
        "tokens": token_ids(plan.directive.text),
        "temperature": 0.0,
        "avg_logprob": -0.1,
        "compression_ratio": 1.0,
        "no_speech_prob": 0.01,
    }


def token_ids(text: str) -> list[int]:
    """The ids of a segment's tokens: the mock's own, one per delta it streams the text in.

    There is no tokenizer here; what matters to a client is how many there are, and that the
    same text always reads the same.
    """
    return [crc32(piece.encode()) % 50257 for piece in pieces(text)]


def _words(plan: ResponsePlan, seconds: float) -> list[dict[str, Any]]:
    """The text's words, spread evenly over the sound's length."""
    words = plan.directive.text.split()
    step = seconds / len(words) if words else 0.0
    return [
        {"word": word, "start": round(index * step, 3), "end": round((index + 1) * step, 3)}
        for index, word in enumerate(words)
    ]


def _stamp(seconds: float, fraction: str) -> str:
    whole, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, second = divmod(whole, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02d}:{minute:02d}:{second:02d}{fraction}{milliseconds:03d}"


def _subtitle(plan: ResponsePlan, fraction: str) -> str:
    """The text as one subtitle line, from the start of the sound to its end."""
    line = f"{_stamp(0.0, fraction)} --> {_stamp(seconds_of(plan), fraction)}"
    text = plan.directive.text
    if fraction == ",":
        return f"1\n{line}\n{text}\n"
    return f"WEBVTT\n\n{line}\n{text}\n"


def transcript_events(plan: ResponsePlan) -> list[dict[str, Any]]:
    """A streamed transcription: the text in deltas of a few characters, then the whole of it."""
    events: list[dict[str, Any]] = [
        {"type": "transcript.text.delta", "delta": piece} for piece in pieces(plan.directive.text)
    ]
    done: dict[str, Any] = {"type": "transcript.text.done", "text": plan.directive.text}
    seconds = seconds_of(plan)
    if seconds:
        done["usage"] = {"type": "duration", "seconds": seconds}
    events.append(done)
    return events


def frame(event: dict[str, Any]) -> bytes:
    """An event of an audio stream, named by its type on an `event:` line."""
    return sse.frame(event, str(event["type"]))


def error_response(
    kind: ErrorKind,
    message: str | None = None,
    status: int | None = None,
    retry_after: int | None = None,
    *,
    request_id: str,
) -> Response:
    """An error of the Audio API: OpenAI's format."""
    return errors.error_response(
        kind,
        message or (FILTERED_MESSAGE if kind is ErrorKind.CONTENT_FILTER else None),
        status,
        retry_after,
        request_id=request_id,
        table=ERRORS,
        body_of=error_body,
    )


def error_body(kind: ErrorKind, message: str | None = None) -> dict[str, Any]:
    """An error in OpenAI's format, with the kind's own type and code for the Audio API."""
    return errors.error_body(kind, message, table=ERRORS)
