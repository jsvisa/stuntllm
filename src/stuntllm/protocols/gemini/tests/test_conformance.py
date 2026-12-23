"""Google's official SDK (`google-genai`) as the client of the Gemini API: an answer is right
only if the SDK parses it."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from typing import Any

import httpx
import pytest
from google.genai import types

from stuntllm.conftest import TEST_KEY, gemini_sdk
from stuntllm.transports import samples

try:
    # The SDK sends through `httpx2` when it is installed, and through `httpx` otherwise, so
    # the error of a dropped connection is one of the two.
    from httpx2 import TransportError
except ImportError:
    from httpx import TransportError

MODEL = "gemini-test"
MARK = "[[stuntllm:{}]]"


def marker(**directive: Any) -> str:
    return MARK.format(json.dumps(directive))


def ask(**directive: Any) -> str:
    return f"hello {marker(**directive)}"


def generate(client: Any, **directive: Any) -> types.GenerateContentResponse:
    return client.models.generate_content(model=MODEL, contents=ask(**directive))


def test_text(gemini_client: Any) -> None:
    response = generate(gemini_client)
    assert response.text == "ok"
    (candidate,) = response.candidates or []
    assert candidate.content.role == "model"
    assert candidate.finish_reason == "STOP"
    assert response.model_version == MODEL
    assert response.response_id


def test_the_sampling_settings_as_the_sdk_writes_them(gemini_client: Any) -> None:
    """The SDK holds `top_k` as a float, so `40` travels as `40.0`."""
    response = gemini_client.models.generate_content(
        model=MODEL,
        contents=ask(),
        config=types.GenerateContentConfig(top_k=40, top_p=0.9, max_output_tokens=100, seed=1),
    )
    assert response.text == "ok"


def test_one_content_with_no_list_around_it_is_read(server_url: str) -> None:
    """As Google's REST examples write it: the marker in the lone part is still obeyed."""
    answer = httpx.post(
        f"{server_url}/v1beta/models/{MODEL}:generateContent",
        json={"contents": {"parts": {"text": ask(text="from a lone part")}}},
        trust_env=False,
    )
    assert answer.status_code == 200, answer.text
    assert answer.json()["candidates"][0]["content"]["parts"] == [{"text": "from a lone part"}]


def test_every_usage_field(gemini_client: Any) -> None:
    response = generate(
        gemini_client, input=1000, output=200, cache_read=300, reasoning=40, image_tokens=100
    )
    usage = response.usage_metadata
    assert usage.prompt_token_count == 1000
    assert usage.candidates_token_count == 160
    assert usage.thoughts_token_count == 40
    assert usage.total_token_count == 1200
    assert usage.cached_content_token_count == 300
    assert [
        (detail.modality, detail.token_count) for detail in usage.prompt_tokens_details or []
    ] == [
        ("TEXT", 900),
        ("IMAGE", 100),
    ]
    # Gemini reports no cache write: nothing in its usage says one.
    assert "cache_write" not in response.model_dump()


def test_the_default_answer_carries_the_default_usage(gemini_client: Any) -> None:
    response = gemini_client.models.generate_content(model=MODEL, contents="no directive")
    assert (
        response.usage_metadata.prompt_token_count,
        response.usage_metadata.total_token_count,
    ) == (
        10,
        15,
    )


def test_blocks_in_the_order_the_test_chose(gemini_client: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    response = generate(
        gemini_client, blocks=[{"type": "tool_call", **call}, {"type": "text", "text": "done"}]
    )
    parts = response.candidates[0].content.parts
    assert [part.function_call.name for part in parts if part.function_call] == ["get_weather"]
    assert parts[0].function_call.args == {"city": "Paris"}
    assert parts[1].text == "done"
    assert response.candidates[0].finish_reason == "STOP"


def test_a_function_call(gemini_client: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris", "days": 3}}
    response = generate(gemini_client, text="", tool_calls=[call])
    part = response.candidates[0].content.parts[0]
    assert part.function_call.name == "get_weather"
    assert part.function_call.args == call["input"]


def test_a_picture_in_the_answer(gemini_client: Any) -> None:
    response = generate(
        gemini_client,
        blocks=[{"type": "text", "text": "here"}, {"type": "image"}],
        input=50,
        output=20,
    )
    parts = response.candidates[0].content.parts
    assert parts[0].text == "here"
    assert parts[1].inline_data.mime_type == "image/png"
    assert parts[1].inline_data.data.startswith(b"\x89PNG")  # type: ignore[union-attr]


def test_thought_parts_only_when_the_request_asked_for_them(gemini_client: Any) -> None:
    # The SDK takes a generation setting at the top level of its config, and nests it under
    # `generationConfig` in the request itself.
    config = {"thinkingConfig": {"includeThoughts": True}}
    asked = ask(thinking="first the weather", text="calling", output=8, reasoning=6)

    with_thoughts = gemini_client.models.generate_content(
        model=MODEL, contents=asked, config=config
    )
    parts = with_thoughts.candidates[0].content.parts
    assert [(part.thought, part.text) for part in parts] == [
        (True, "first the weather"),
        (None, "calling"),
    ]
    assert parts[0].thought_signature, "a thought carries its signature"

    plain = gemini_client.models.generate_content(model=MODEL, contents=asked)
    assert [(part.thought, part.text) for part in plain.candidates[0].content.parts] == [
        (None, "calling")
    ]
    # The thoughts were still thought, so their tokens are still reported beside the rest.
    assert (
        plain.usage_metadata.thoughts_token_count,
        plain.usage_metadata.candidates_token_count,
    ) == (
        6,
        2,
    )


def test_stream(gemini_client: Any) -> None:
    chunks = list(
        gemini_client.models.generate_content_stream(
            model=MODEL, contents=ask(text="Hello there", input=7, output=2)
        )
    )
    assert "".join(chunk.text or "" for chunk in chunks) == "Hello there"
    assert chunks[-1].candidates[0].finish_reason == "STOP"
    assert chunks[-1].candidates[0].content.parts == []
    assert (chunks[-1].usage_metadata.prompt_token_count) == 7
    assert chunks[-1].usage_metadata.candidates_token_count == 2
    assert chunks[-1].model_version == MODEL


def test_text_arrives_in_more_than_one_part(gemini_client: Any) -> None:
    chunks = list(
        gemini_client.models.generate_content_stream(model=MODEL, contents=ask(text="abcdefghijkl"))
    )
    assert [chunk.text for chunk in chunks if chunk.text] == ["abcd", "efgh", "ijkl"]


def test_a_stream_of_a_function_call(gemini_client: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    chunks = list(
        gemini_client.models.generate_content_stream(
            model=MODEL, contents=ask(text="", tool_calls=[call])
        )
    )
    calls = [
        part.function_call
        for chunk in chunks
        for part in chunk.candidates[0].content.parts
        if part.function_call
    ]
    assert (calls[0].name, calls[0].args) == ("get_weather", {"city": "Paris"})


def test_count_tokens(gemini_client: Any) -> None:
    counted = gemini_client.models.count_tokens(model=MODEL, contents=ask(input=21))
    assert counted.total_tokens == 21


def test_a_filtered_answer_ends_with_safety(gemini_client: Any) -> None:
    response = generate(gemini_client, fault="content_filter")
    candidate = response.candidates[0]
    assert candidate.finish_reason == "SAFETY"
    assert candidate.content.parts == []
    assert any(rating.blocked for rating in candidate.safety_ratings or [])
    assert response.prompt_feedback is None


def test_a_blocked_prompt_has_no_candidate(gemini_client: Any) -> None:
    response = generate(gemini_client, fault="content_filter", output=0)
    assert response.candidates is None
    assert response.prompt_feedback.block_reason == "SAFETY"


def test_rate_limit(gemini_client: Any) -> None:
    from google.genai import errors

    with pytest.raises(errors.APIError) as caught:
        generate(gemini_client, fault="429", retry_after=3)
    assert caught.value.code == 429
    assert caught.value.status == "RESOURCE_EXHAUSTED"


def test_every_error_kind(gemini_client: Any) -> None:
    from google.genai import errors

    for fault, status, name in [
        ("500", 500, "INTERNAL"),
        ("overloaded", 503, "UNAVAILABLE"),
        ("unauthorized", 401, "UNAUTHENTICATED"),
        ("context_too_long", 400, "INVALID_ARGUMENT"),
    ]:
        with pytest.raises(errors.APIError) as caught:
            generate(gemini_client, fault=fault)
        assert (caught.value.code, caught.value.status) == (status, name), fault


def test_a_bad_directive_says_what_is_wrong(gemini_client: Any) -> None:
    from google.genai import errors

    with pytest.raises(errors.APIError) as caught:
        generate(gemini_client, no_such_key=1)
    assert "no_such_key" in caught.value.message
    assert "body channel" in caught.value.message


def test_embeddings(gemini_client: Any) -> None:
    # Two contents, not two strings: the SDK joins strings that sit side by side into one.
    response = gemini_client.models.embed_content(
        model="gemini-embedding-test",
        contents=[
            types.Content(parts=[types.Part(text="first")]),
            types.Content(parts=[types.Part(text=marker(input=21))]),
        ],
        config={"output_dimensionality": 4},
    )
    assert [len(embedding.values) for embedding in response.embeddings or []] == [4, 4]
    assert response.embeddings[0].values != response.embeddings[1].values
    assert response.usage_metadata.prompt_token_count == 21


def test_the_log_keeps_the_model_and_never_the_key(gemini_client: Any, http: httpx.Client) -> None:
    gemini_client.models.generate_content(model=MODEL, contents=ask(tag="logged"))
    entry = http.get("/stuntllm/requests", params={"tag": "logged"}).json()["requests"][0]
    assert (entry["protocol"], entry["model"], entry["status"]) == ("gemini", MODEL, 200)
    assert entry["headers"]["x-goog-api-key"] == "<redacted>"


# --- faults ---


def test_a_midstream_error_is_raised_by_the_sdk(gemini_client: Any) -> None:
    """A stream that has started turns into an error object: the SDK raises it."""
    from google.genai import errors

    with pytest.raises(errors.ServerError) as caught:
        list(
            gemini_client.models.generate_content_stream(
                model=MODEL, contents=ask(text="abcdefghijkl", fault="midstream")
            )
        )
    assert (caught.value.code, caught.value.status) == (503, "UNAVAILABLE")


def test_a_cut_stream_ends_before_its_last_answer(gemini_client: Any) -> None:
    seen: list[str] = []

    def read() -> None:
        stream = gemini_client.models.generate_content_stream(
            model=MODEL, contents=ask(text="abcdefghijkl", fault="cut")
        )
        seen.extend(chunk.text or "" for chunk in stream)

    with pytest.raises(TransportError):
        read()
    # Four answers were due; half arrived, and with them neither the end nor the usage.
    assert seen == ["abcd", "efgh"]


def test_the_faults_of_the_connection(gemini_client: Any) -> None:
    with pytest.raises(TransportError):
        generate(gemini_client, fault="reset")
    with pytest.raises(TransportError):
        generate(gemini_client, fault="hang", delay_ms=200)
    with pytest.raises(TransportError):
        generate(gemini_client, fault="cut")


def test_a_retry_succeeds_once_the_fault_is_spent(gemini_client: Any) -> None:
    from google.genai import errors

    directive: dict[str, Any] = {"fault": "429", "retry_after": 0, "fail_times": 1}
    with pytest.raises(errors.ClientError):
        generate(gemini_client, **directive)
    assert generate(gemini_client, **directive).text == "ok"


# --- what else a client of the SDK does ---


def test_the_async_client_streams_and_asks(server_url: str) -> None:
    async def run() -> str:
        client = gemini_sdk(server_url)
        try:
            text = ""
            stream = await client.aio.models.generate_content_stream(
                model=MODEL, contents=ask(text="Hello there")
            )
            async for chunk in stream:
                text += chunk.text or ""
            response = await client.aio.models.generate_content(model=MODEL, contents=ask(input=3))
            return f"{text}|{response.usage_metadata.prompt_token_count}"
        finally:
            await client.aio.aclose()
            client.close()

    assert asyncio.run(run()) == "Hello there|3"


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = gemini_sdk(f"{server_url}/gw/dep-a")
    try:
        client.models.generate_content(model=MODEL, contents=ask(tag="labelled"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["status"]) == ("gw/dep-a", "gemini", 200)


def test_a_picture_sent_by_the_sdk_is_logged_by_what_it_is(
    gemini_client: Any, http: httpx.Client
) -> None:
    picture = samples.image("png")
    response = gemini_client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=picture.data, mime_type=picture.content_type),
                    types.Part(text=ask(tag="picture")),
                ],
            )
        ],
    )
    assert response.text == "ok"
    log = http.get("/stuntllm/requests")
    assert base64.b64encode(picture.data).decode() not in log.text
    (entry,) = log.json()["requests"]
    assert entry["body"]["contents"][0]["parts"][0]["inlineData"]["data"] == {
        "content_type": "image/png",
        "size": picture.size,
    }


def test_the_default_api_version_of_the_sdk_is_served(server_url: str, http: httpx.Client) -> None:
    """A client that names no API version sends to the SDK's own default."""
    from google import genai

    client = genai.Client(api_key=TEST_KEY, http_options={"base_url": server_url})
    try:
        client.models.generate_content(model=MODEL, contents=ask(tag="version"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "version"}).json()["requests"][0]
    assert re.match(r"^/v1[a-z0-9]*/models/", entry["path"]), entry["path"]
