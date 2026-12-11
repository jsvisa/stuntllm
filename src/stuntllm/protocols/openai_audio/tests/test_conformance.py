"""OpenAI's official SDK as the client: an answer is right only if the SDK parses it."""

from __future__ import annotations

import io
import json
import mimetypes
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI

from stuntllm.transports import samples

TRANSCRIBE = "gpt-4o-transcribe"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def spoken(**directive: Any) -> str:
    return f"Hello there {marker(**directive)}"


def clip() -> io.BufferedReader:
    """The sound to transcribe: the mock's own, under a name that says what it is."""
    uploaded = io.BytesIO(samples.audio("wav").data)
    uploaded.name = "clip.wav"  # type: ignore[attr-defined]
    return uploaded  # type: ignore[return-value]


def transcribe(openai_client: OpenAI, **options: Any) -> Any:
    return openai_client.audio.transcriptions.create(
        model=options.pop("model", "whisper-1"),
        file=clip(),
        prompt=f"someone speaking {marker(**options.pop('directive', {}))}",
        **options,
    )


def test_speech_answers_a_sound(openai_client: OpenAI, http: httpx.Client) -> None:
    sound = openai_client.audio.speech.create(
        model="gpt-4o-mini-tts", voice="coral", input=spoken(tag="speech")
    )
    assert sound.content.startswith(b"ID3")
    entry = http.get("/stuntllm/requests", params={"tag": "speech"}).json()["requests"][0]
    assert entry["model"] == "gpt-4o-mini-tts"


def sound_headers(http: httpx.Client, **body: Any) -> httpx.Headers:
    """The headers of a speech answer, read without the SDK: it hands back the sound alone."""
    spoken_body = {"model": "gpt-4o-mini-tts", "voice": "coral", "input": "Hello", **body}
    with http.stream("POST", "/v1/audio/speech", json=spoken_body) as response:
        assert response.status_code == 200
        return response.headers


@pytest.mark.parametrize("sound_format", sorted(samples.AUDIO_FORMATS))
def test_every_sound_format_is_a_real_file(openai_client: OpenAI, sound_format: str) -> None:
    sound = openai_client.audio.speech.create(
        model="gpt-4o-mini-tts", voice="coral", input=spoken(), response_format=sound_format
    )
    assert sound.content == samples.audio(sound_format).data


@pytest.mark.parametrize("sound_format", sorted(samples.AUDIO_FORMATS))
def test_every_sound_format_is_answered_as_its_own_type(
    http: httpx.Client, sound_format: str
) -> None:
    assert (
        sound_headers(http, response_format=sound_format)["content-type"]
        == (samples.AUDIO_TYPES[sound_format])
    )


def test_the_headers_of_a_speech_answer(http: httpx.Client) -> None:
    headers = sound_headers(http)
    assert headers["x-request-id"]
    assert headers["x-ratelimit-remaining-requests"] == "4999"


def test_a_sound_arrives_as_it_is_made(openai_client: OpenAI) -> None:
    with openai_client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="coral",
        input=spoken(),
        response_format="wav",
        stream_format="audio",
    ) as answer:
        assert answer.status_code == 200
        assert answer.headers["content-type"] == "audio/wav"
        chunks = [chunk for chunk in answer.iter_bytes() if chunk]
    assert len(chunks) > 1
    assert b"".join(chunks) == samples.audio("wav").data


def test_a_sound_may_arrive_as_events(openai_client: OpenAI) -> None:
    import base64

    with openai_client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="coral",
        input=spoken(),
        stream_format="sse",
    ) as answer:
        assert answer.headers["content-type"].startswith("text/event-stream")
        events = [
            json.loads(line[len("data: ") :])
            for line in answer.iter_lines()
            if line.startswith("data: ")
        ]
    assert events[-1]["type"] == "speech.audio.done"
    assert base64.b64decode(events[-1]["audio"]) == samples.audio("mp3").data


def test_a_transcription_in_json(openai_client: OpenAI) -> None:
    result = transcribe(openai_client, directive={"text": "Hello there."})
    assert result.text == "Hello there."
    assert result.model_dump(exclude_none=True).keys() >= {"text"}


def test_a_transcription_in_plain_text(openai_client: OpenAI) -> None:
    result = transcribe(openai_client, response_format="text", directive={"text": "Hello there."})
    assert result == "Hello there."


def test_a_verbose_transcription_reports_the_length_the_test_set(openai_client: OpenAI) -> None:
    result = transcribe(
        openai_client,
        response_format="verbose_json",
        language="nl",
        directive={"text": "Hello there.", "seconds": 2.98},
    )
    assert result.text == "Hello there."
    assert (result.language, result.task) == ("nl", "transcribe")
    assert result.duration == 2.98
    assert result.usage is not None
    assert (result.usage.type, result.usage.seconds) == ("duration", 2.98)
    (segment,) = result.segments or []
    assert (segment.start, segment.end, segment.text) == (0.0, 2.98, "Hello there.")
    assert len(segment.tokens) == 3


def test_a_verbose_transcription_reads_the_length_from_the_sound(openai_client: OpenAI) -> None:
    result = transcribe(openai_client, response_format="verbose_json")
    assert result.duration == pytest.approx(0.1)
    assert result.usage is not None
    assert result.usage.seconds == pytest.approx(0.1)


def test_a_verbose_transcription_with_a_timestamp_per_word(openai_client: OpenAI) -> None:
    result = transcribe(
        openai_client,
        response_format="verbose_json",
        timestamp_granularities=["word"],
        directive={"text": "Hello there", "seconds": 2.0},
    )
    assert [(word.word, word.start, word.end) for word in result.words or []] == [
        ("Hello", 0.0, 1.0),
        ("there", 1.0, 2.0),
    ]


def test_subtitles(openai_client: OpenAI) -> None:
    srt = transcribe(
        openai_client, response_format="srt", directive={"text": "Hello there.", "seconds": 1.5}
    )
    assert srt == "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n"
    vtt = transcribe(
        openai_client, response_format="vtt", directive={"text": "Hello there.", "seconds": 1.5}
    )
    assert vtt == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello there.\n"


def test_a_streamed_transcription_sends_events(openai_client: OpenAI) -> None:
    stream = openai_client.audio.transcriptions.create(
        model=TRANSCRIBE,
        file=clip(),
        prompt=spoken(text="Hello there.", seconds=1.2),
        stream=True,
    )
    events = list(stream)
    assert events[0].type == "transcript.text.delta"
    assert events[-1].type == "transcript.text.done"
    assert "".join(event.delta for event in events if event.type == "transcript.text.delta") == (
        "Hello there."
    )
    done = events[-1]
    assert done.type == "transcript.text.done"
    assert done.text == "Hello there."
    assert done.usage is not None
    assert done.usage.type == "duration"
    assert done.usage.seconds == 1.2


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_translation_answers_in_english(openai_client: OpenAI) -> None:
    result = openai_client.audio.translations.create(
        model="whisper-1",
        file=clip(),
        response_format="verbose_json",
        prompt=spoken(text="Hello.", seconds=4.0),
    )
    assert (result.language, result.text, result.duration) == ("english", "Hello.", 4.0)


def test_the_log_keeps_the_sound_by_what_it_is(openai_client: OpenAI, http: httpx.Client) -> None:
    transcribe(openai_client, directive={"tag": "sound"})
    text = http.get("/stuntllm/requests").text
    entry = http.get("/stuntllm/requests", params={"tag": "sound"}).json()["requests"][0]
    sound = entry["body"]["files"]["file"]
    # The type is the one the client declared for the upload, which httpx reads off the name with
    # the platform's MIME table: `audio/x-wav` on macOS, `audio/vnd.wave` on Linux under 3.14.
    assert sound["content_type"] == mimetypes.guess_type("clip.wav")[0]
    assert sound["filename"] == "clip.wav"
    assert sound["size"] == samples.audio("wav").size
    assert entry["body"]["fields"]["model"] == "whisper-1"
    assert samples.audio("wav").data.decode("latin-1") not in text


def test_the_log_keeps_what_a_speech_answer_is_billed_by(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    openai_client.audio.speech.create(
        model="gpt-4o-mini-tts", voice="coral", input=spoken(characters=31, tag="speech")
    )
    entry = http.get("/stuntllm/requests", params={"tag": "speech"}).json()["requests"][0]
    assert entry["usage"]["characters"] == 31
    assert (entry["protocol"], entry["model"]) == ("openai_audio", "gpt-4o-mini-tts")


def test_a_rate_limit(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.audio.speech.create(
            model="tts-1", voice="alloy", input=spoken(fault="429", retry_after=0)
        )
    assert caught.value.status_code == 429


def test_a_content_filter_is_a_bad_request(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        transcribe(openai_client, directive={"fault": "content_filter"})
    assert caught.value.code == "content_filter"


def test_an_unauthorized_request(openai_client: OpenAI) -> None:
    with pytest.raises(openai.AuthenticationError) as caught:
        openai_client.audio.speech.create(
            model="tts-1", voice="alloy", input=spoken(fault="unauthorized")
        )
    assert caught.value.status_code == 401


def test_a_request_without_a_sound_is_a_bad_request(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError):
        openai_client.audio.transcriptions.create(model="whisper-1", file=b"", prompt="hi")


def test_a_bad_directive_says_what_is_wrong(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.audio.speech.create(
            model="tts-1", voice="alloy", input=spoken(seconds="soon")
        )
    assert "seconds" in caught.value.message
    assert "body channel" in caught.value.message


def test_reset_is_a_connection_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIConnectionError):
        openai_client.audio.speech.create(model="tts-1", voice="alloy", input=spoken(fault="reset"))


def test_a_cut_sound_stops_short_of_what_it_declared(http: httpx.Client) -> None:
    body = {
        "model": "tts-1",
        "voice": "alloy",
        "input": spoken(fault="cut"),
        "response_format": "wav",
    }
    with pytest.raises(httpx.RemoteProtocolError):
        http.post("/v1/audio/speech", json=body)
    assert http.get("/stuntllm/requests").json()["requests"][0]["status"] == 200


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = OpenAI(
        base_url=f"{server_url}/gw/dep-a/v1", api_key="stuntllm-test-key", max_retries=0
    )
    try:
        client.audio.speech.create(model="tts-1", voice="alloy", input=spoken(tag="labelled"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["path"]) == (
        "gw/dep-a",
        "openai_audio",
        "/gw/dep-a/v1/audio/speech",
    )
