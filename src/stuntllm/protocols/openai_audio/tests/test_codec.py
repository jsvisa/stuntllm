"""openai_audio.codec: speech, transcription and translation, read and written, without a server."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from typing import Any

import pytest

from stuntllm.core.bodies import Upload
from stuntllm.core.directives import Channel, Resolved, parse_directive, resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_audio.codec import OpenAIAudioCodec
from stuntllm.protocols.openai_compat import audio
from stuntllm.protocols.openai_compat.audio import duration_of
from stuntllm.tests.helpers import collect, counter, parse_sse
from stuntllm.transports import samples

CODEC = OpenAIAudioCodec()
SPEECH = "/v1/audio/speech"
TRANSCRIPTIONS = "/v1/audio/transcriptions"
TRANSLATIONS = "/v1/audio/translations"
WAV = samples.audio("wav")
FORM_TYPE = (("content-type", "multipart/form-data; boundary=b"),)
SEGMENT = {
    "id": 0,
    "seek": 0,
    "start": 0.0,
    "end": 2.5,
    "text": "Hello there",
    "tokens": audio.token_ids("Hello there"),
    "temperature": 0.0,
    "avg_logprob": -0.1,
    "compression_ratio": 1.0,
    "no_speech_prob": 0.01,
}


def speech_request(**body: Any) -> IncomingRequest:
    spoken = {"model": "tts-1", "input": "Hello there", "voice": "alloy", **body}
    return IncomingRequest("POST", SPEECH, "speech", {}, (), (), json.dumps(spoken).encode())


def form(operation: str, path: str, *parts: tuple[str, str, str, bytes]) -> IncomingRequest:
    """A transcription request as a multipart form: `(field, filename, content type, content)`."""
    body = b""
    for name, filename, content_type, content in parts:
        head = f'Content-Disposition: form-data; name="{name}"'
        head += f'; filename="{filename}"' if filename else ""
        if content_type:
            head += f"\r\nContent-Type: {content_type}"
        body += b"--b\r\n" + head.encode() + b"\r\n\r\n" + content + b"\r\n"
    return IncomingRequest("POST", path, operation, {}, (), FORM_TYPE, body + b"--b--\r\n")


def upload(**fields: str) -> IncomingRequest:
    """A transcription of the sample sound, with `fields` beside it."""
    return form(
        "transcriptions",
        TRANSCRIPTIONS,
        *((key, "", "", value.encode()) for key, value in fields.items()),
        ("file", "clip.wav", "audio/wav", WAV.data),
    )


def plan_for(request: IncomingRequest, directive: dict[str, Any] | None = None) -> ResponsePlan:
    """Parse `request` with the codec and build the plan, as the server would.

    With a `directive`, it is the plan for that directive; without one, it is the plan for
    whatever directive the request itself carries.
    """
    description = CODEC.parse(request)
    resolved = (
        Resolved(parse_directive(directive), Channel.BODY)
        if directive is not None
        else resolve_directive(body=description.body_markers)
    )
    return build_plan(
        resolved.directive,
        CODEC.parse(request),
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def speech(directive: dict[str, Any] | None = None, **body: Any) -> ResponsePlan:
    return plan_for(speech_request(**body), directive)


def transcript(request: IncomingRequest, directive: dict[str, Any] | None = None) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_for(request, directive)).body)


def events_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    return [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(plan))))]


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", SPEECH, "speech"),
        Route("POST", TRANSCRIPTIONS, "transcriptions"),
        Route("POST", TRANSLATIONS, "translations"),
    )
    assert CODEC.name == "openai_audio"


def test_a_speech_request_is_read() -> None:
    description = CODEC.parse(
        speech_request(model="gpt-4o-mini-tts", voice="coral", response_format="opus")
    )
    assert isinstance(description, RequestDescription)
    assert (description.model, description.format, description.stream) == (
        "gpt-4o-mini-tts",
        "opus",
        False,
    )
    assert description.body_markers == ("Hello there",)
    assert description.cache_style is None


def test_a_speech_answer_streams_only_when_a_stream_format_is_asked_for() -> None:
    plain = speech().request
    chunks = speech(stream_format="audio").request
    events = speech(stream_format="sse").request
    assert (plain.stream, chunks.stream, events.stream) == (False, True, True)
    assert (chunks.events, events.events) == (False, True)
    assert plain.format == "mp3", "the default sound is an MP3"


def test_a_marker_may_sit_in_the_text_to_speak() -> None:
    request = speech_request(input='Hello [[stuntllm:{"input": 3, "text": "Hi"}]]')
    plan = plan_for(request)
    assert plan.directive.input == 3
    assert plan.blocks[0].text == "Hi"


def test_a_transcription_request_is_read_from_its_form() -> None:
    description = CODEC.parse(
        upload(model="whisper-1", response_format="verbose_json", language="nl")
    )
    assert (description.model, description.format, description.language) == (
        "whisper-1",
        "verbose_json",
        "nl",
    )
    assert description.duration == pytest.approx(0.1), "the WAV header says how long it is"
    assert description.stream is False
    streamed = CODEC.parse(upload(model="gpt-4o-transcribe", stream="true", response_format="text"))
    assert (streamed.stream, streamed.format) == (True, "text")
    by_words = upload(
        model="whisper-1", response_format="verbose_json", **{"timestamp_granularities[]": "word"}
    )
    assert CODEC.parse(by_words).by_words is True


def test_a_marker_may_sit_in_the_prompt_field() -> None:
    request = upload(model="whisper-1", prompt='hear this [[stuntllm:{"text": "Hi"}]]')
    plan = plan_for(request)
    assert plan.blocks[0].text == "Hi"


def test_a_translation_is_english() -> None:
    request = form(
        "translations",
        TRANSLATIONS,
        ("model", "", "", b"whisper-1"),
        ("file", "clip.wav", "audio/wav", WAV.data),
    )
    description = CODEC.parse(request)
    assert (description.operation, description.language) == ("translations", "english")


def test_a_request_without_a_sound_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(IncomingRequest("POST", TRANSCRIPTIONS, "transcriptions", {}, (), (), b"{}"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    with pytest.raises(RefusedError):
        CODEC.parse(IncomingRequest("POST", SPEECH, "speech", {}, (), (), b"not json"))


def test_a_segments_token_ids_are_the_mocks_own_and_stable() -> None:
    ids = audio.token_ids("Hello there")
    assert len(ids) == 3
    assert ids == audio.token_ids("Hello there")
    assert all(0 <= identifier < 50257 for identifier in ids)
    assert audio.token_ids("") == []


def test_the_length_of_a_sound_is_read_from_its_bytes() -> None:
    header = b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, 1, 24_000, 48_000, 2, 16)
    wav = header + b"data" + struct.pack("<I", 4800) + bytes(4800)
    assert duration_of(Upload("file", wav, "clip", "audio/wav")) == pytest.approx(0.1)
    assert duration_of(Upload("file", bytes(4800), "clip", "audio/pcm")) == pytest.approx(0.1)
    assert duration_of(Upload("file", b"", "clip", "audio/pcm")) == 0.0
    compressed = Upload("file", samples.audio("mp3").data, "clip.mp3", "audio/mpeg")
    assert duration_of(compressed) == 0.0, "a compressed sound says nothing"
    assert duration_of(None) == 0.0


# --- speech ---


@pytest.mark.parametrize("asked", sorted(samples.AUDIO_FORMATS))
def test_a_speech_answer_is_a_sound_of_the_format_asked_for(asked: str) -> None:
    plan = speech(response_format=asked)
    response: Response = CODEC.encode(plan)
    sample = samples.audio(asked)
    assert response.status == 200
    assert dict(response.headers)["content-type"] == sample.content_type
    assert dict(response.headers)["x-request-id"] == plan.id
    assert response.body == sample.data


def test_a_streamed_sound_arrives_in_chunks_with_no_declared_length() -> None:
    plan = speech(response_format="wav", stream_format="audio")
    chunks = asyncio.run(collect(CODEC.stream(plan)))
    assert len(chunks) > 1
    assert b"".join(chunks) == WAV.data
    assert all(0 < len(chunk) <= 960 for chunk in chunks)
    headers = dict(CODEC.stream_headers(plan))
    assert headers["content-type"] == "audio/wav"
    assert headers["x-request-id"] == plan.id


def test_a_streamed_sound_may_be_asked_for_as_events() -> None:
    plan = speech(response_format="mp3", stream_format="sse")
    events = events_of(plan)
    assert events[0]["type"] == "speech.audio.delta"
    assert events[-1]["type"] == "speech.audio.done"
    assert base64.b64decode(events[-1]["audio"]) == samples.audio("mp3").data
    assert "".join(event["delta"] for event in events[:-1]) == events[-1]["audio"]
    assert dict(CODEC.stream_headers(plan))["content-type"] == "text/event-stream; charset=utf-8"


# --- transcription and translation ---


def test_the_formats_a_transcription_answers_in() -> None:
    cases = {
        "json": ({"text": "Hello there"}, "application/json"),
        "text": ("Hello there", "text/plain; charset=utf-8"),
        "srt": ("1\n00:00:00,000 --> 00:00:02,500\nHello there\n", "application/x-subrip"),
        "vtt": ("WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nHello there\n", "text/vtt"),
    }
    for asked, (expected, kind) in cases.items():
        request = upload(model="whisper-1", response_format=asked)
        response = CODEC.encode(plan_for(request, {"text": "Hello there", "seconds": 2.5}))
        assert dict(response.headers)["content-type"].startswith(kind), asked
        if isinstance(expected, str):
            assert response.body.decode() == expected, asked
        else:
            assert json.loads(response.body) == expected, asked


def test_the_verbose_json_reports_the_length_the_test_set() -> None:
    request = upload(model="whisper-1", response_format="verbose_json", language="nl")
    body = transcript(request, {"text": "Hello there", "seconds": 2.5})
    assert body == {
        "task": "transcribe",
        "language": "nl",
        "duration": 2.5,
        "text": "Hello there",
        "segments": [SEGMENT],
        "usage": {"type": "duration", "seconds": 2.5},
    }


def test_without_a_length_the_verbose_json_reads_it_from_the_sound() -> None:
    request = upload(model="whisper-1", response_format="verbose_json")
    body = transcript(request, {"text": "Hello there", "seconds": 0})
    assert body["duration"] == pytest.approx(0.1)
    assert body["language"] == "en"
    assert body["usage"]["type"] == "duration"
    assert body["usage"]["seconds"] == pytest.approx(0.1)
    assert body["segments"][0]["end"] == pytest.approx(0.1)
    assert "words" not in body


def test_words_are_timestamped_when_asked_for() -> None:
    request = upload(
        model="whisper-1",
        response_format="verbose_json",
        **{"timestamp_granularities[]": "word"},
    )
    body = transcript(request, {"text": "Hello there", "seconds": 2.0})
    assert body["words"] == [
        {"word": "Hello", "start": 0.0, "end": 1.0},
        {"word": "there", "start": 1.0, "end": 2.0},
    ]


def test_a_translation_answers_in_english_without_a_usage() -> None:
    request = form(
        "translations",
        TRANSLATIONS,
        ("model", "", "", b"whisper-1"),
        ("response_format", "", "", b"verbose_json"),
        ("file", "clip.wav", "audio/wav", WAV.data),
    )
    body = transcript(request, {"text": "Hello", "seconds": 4.0})
    assert (body["language"], body["text"]) == ("english", "Hello")
    assert "task" not in body
    assert "usage" not in body
    assert body["segments"][0]["end"] == 4.0


def test_a_streamed_transcription_sends_its_text_in_named_events() -> None:
    request = upload(model="gpt-4o-transcribe", stream="true")
    plan = plan_for(request, {"text": "Hello there", "seconds": 3.0})
    assert events_of(plan) == [
        {"type": "transcript.text.delta", "delta": "Hell"},
        {"type": "transcript.text.delta", "delta": "o th"},
        {"type": "transcript.text.delta", "delta": "ere"},
        {
            "type": "transcript.text.done",
            "text": "Hello there",
            "usage": {"type": "duration", "seconds": 3.0},
        },
    ]
    frames = asyncio.run(collect(CODEC.stream(plan)))
    assert frames[0].startswith(
        b'event: transcript.text.delta\ndata: {"type":"transcript.text.delta"'
    )
    assert dict(CODEC.stream_headers(plan))["content-type"] == "text/event-stream; charset=utf-8"


# --- errors ---


def test_a_content_filter_is_an_error_because_an_audio_answer_has_no_stop_reason() -> None:
    for plan in (
        speech({"fault": "content_filter"}),
        plan_for(upload(), {"fault": "content_filter"}),
    ):
        response: Response = CODEC.encode(plan)
        assert response.status == 400
        error = json.loads(response.body)["error"]
        assert (error["code"], error["type"]) == ("content_filter", "invalid_request_error")


def test_errors_use_openais_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=5)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "5")
    assert json.loads(limited.body)["error"]["code"] == "rate_limit_exceeded"
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503
    assert CODEC.error(ErrorKind.UNAUTHORIZED).status == 401
    assert CODEC.error(ErrorKind.CONTENT_FILTER).status == 400


def test_the_in_stream_error_is_openais() -> None:
    frame = CODEC.stream_error(speech(), ErrorKind.OVERLOADED, 3)
    assert parse_sse([frame])[0][1]["error"]["type"] == "server_error"
