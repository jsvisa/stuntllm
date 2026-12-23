"""Google's official SDK (`google-genai`) as the client of Vertex AI: an answer is right only if
the SDK parses it.

The SDK is used in Vertex AI's express mode, which takes an API key: the only mode in which it
looks for no credential on the machine it runs on.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from google.genai import types

MODEL = "gemini-test"
MARK = "[[stuntllm:{}]]"
VERTEX = "/v1/projects/stuntllm-tests/locations/us-central1/publishers/google/models"


def marker(**directive: Any) -> str:
    return MARK.format(json.dumps(directive))


def ask(**directive: Any) -> str:
    return f"hello {marker(**directive)}"


def generate(client: Any, **directive: Any) -> types.GenerateContentResponse:
    return client.models.generate_content(model=MODEL, contents=ask(**directive))


def test_text_and_the_path_it_took(vertex_client: Any, http: httpx.Client) -> None:
    response = generate(vertex_client, tag="v")
    assert response.text == "ok"
    assert response.candidates[0].finish_reason == "STOP"
    assert response.model_version == MODEL
    (entry,) = http.get("/stuntllm/requests", params={"tag": "v"}).json()["requests"]
    assert entry["path"] == f"{VERTEX}/{MODEL}:generateContent"
    assert (entry["protocol"], entry["model"]) == ("vertex_ai", MODEL)


def test_the_settings_the_sdk_sends_in_vertex_mode(vertex_client: Any) -> None:
    response = vertex_client.models.generate_content(
        model=MODEL,
        contents=ask(),
        config=types.GenerateContentConfig(
            service_tier=types.ServiceTier.FLEX,
            model_selection_config=types.ModelSelectionConfig(),
            audio_transcription_config=types.AudioTranscriptionConfig(),
            tool_config=types.ToolConfig(include_server_side_tool_invocations=True),
            safety_settings=[
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_IMAGE_HATE,
                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                )
            ],
        ),
    )
    assert response.text == "ok"


def test_every_usage_field(vertex_client: Any) -> None:
    response = generate(
        vertex_client, input=1000, output=200, cache_read=300, reasoning=40, image_tokens=100
    )
    usage = response.usage_metadata
    assert (usage.prompt_token_count, usage.cached_content_token_count) == (1000, 300)
    assert (usage.candidates_token_count, usage.thoughts_token_count) == (160, 40)
    assert usage.total_token_count == 1200


def test_blocks_in_the_order_the_test_chose(vertex_client: Any) -> None:
    response = generate(
        vertex_client,
        blocks=[
            {"type": "text", "text": "here"},
            {"type": "image"},
            {"type": "tool_call", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    )
    parts = response.candidates[0].content.parts
    assert [(part.text, part.thought) for part in parts if part.text] == [("here", None)]
    assert parts[1].inline_data.data.startswith(b"\x89PNG")  # type: ignore[union-attr]
    assert parts[2].function_call.args == {"city": "Paris"}


def test_a_thought_part(vertex_client: Any) -> None:
    response = vertex_client.models.generate_content(
        model=MODEL,
        contents=ask(thinking="first the weather", text="calling", reasoning=7),
        config={"thinkingConfig": {"includeThoughts": True}},
    )
    parts = response.candidates[0].content.parts
    assert [(part.thought, part.text) for part in parts] == [
        (True, "first the weather"),
        (None, "calling"),
    ]
    assert parts[0].thought_signature


def test_stream(vertex_client: Any, http: httpx.Client) -> None:
    chunks = list(
        vertex_client.models.generate_content_stream(
            model=MODEL, contents=ask(text="Hello there", input=7, output=2, tag="stream")
        )
    )
    assert "".join(chunk.text or "" for chunk in chunks) == "Hello there"
    assert chunks[-1].candidates[0].finish_reason == "STOP"
    assert chunks[-1].usage_metadata.total_token_count == 9
    (entry,) = http.get("/stuntllm/requests", params={"tag": "stream"}).json()["requests"]
    assert entry["stream"] is True
    assert entry["path"] == f"{VERTEX}/{MODEL}:streamGenerateContent"


def test_count_tokens(vertex_client: Any) -> None:
    counted = vertex_client.models.count_tokens(
        model=MODEL, contents={"parts": [{"text": ask(input=21)}]}
    )
    assert counted.total_tokens == 21


def test_a_blocked_prompt_and_a_filtered_answer(vertex_client: Any) -> None:
    blocked = generate(vertex_client, fault="content_filter", output=0)
    assert (blocked.candidates, blocked.prompt_feedback.block_reason) == (None, "SAFETY")
    filtered = generate(vertex_client, fault="content_filter")
    assert filtered.candidates[0].finish_reason == "SAFETY"


def test_errors(vertex_client: Any) -> None:
    from google.genai import errors

    with pytest.raises(errors.ServerError) as caught:
        generate(vertex_client, fault="overloaded")
    assert (caught.value.code, caught.value.status) == (503, "UNAVAILABLE")
    with pytest.raises(errors.ClientError) as caught:
        generate(vertex_client, fault="429", retry_after=3)
    assert (caught.value.code, caught.value.status) == (429, "RESOURCE_EXHAUSTED")


def test_embed_content(vertex_client: Any, http: httpx.Client) -> None:
    """A Gemini embedding model on Vertex AI: one text goes to `embedContent`."""
    response = vertex_client.models.embed_content(
        model="gemini-embedding-test",
        contents=types.Content(parts=[types.Part(text=marker(input=21))]),
        config={"output_dimensionality": 4},
    )
    assert len(response.embeddings[0].values) == 4
    assert response.embeddings[0].statistics.token_count == 21
    (entry,) = http.get("/stuntllm/requests").json()["requests"]
    assert entry["path"].endswith("/models/gemini-embedding-test:embedContent")


def test_batch_embed_contents(vertex_client: Any, http: httpx.Client) -> None:
    response = vertex_client.models.embed_content(
        model="gemini-embedding-test",
        contents=[
            types.Content(parts=[types.Part(text="first")]),
            types.Content(parts=[types.Part(text="second")]),
        ],
        config={"output_dimensionality": 4},
    )
    assert [len(embedding.values) for embedding in response.embeddings or []] == [4, 4]
    (entry,) = http.get("/stuntllm/requests").json()["requests"]
    assert entry["path"].endswith(":batchEmbedContents")
    assert entry["body"]["requests"][1]["embedContentConfig"] == {"outputDimensionality": 4}


def test_predict_for_a_text_embedding_model(vertex_client: Any, http: httpx.Client) -> None:
    """A text embeddings model on Vertex AI answers `predict`, which is billed by characters."""
    response = vertex_client.models.embed_content(
        model="text-embedding-test",
        contents=[types.Content(parts=[types.Part(text="first")]), "second"],
        config={"output_dimensionality": 4},
    )
    assert [len(item.values) for item in response.embeddings or []] == [4, 4]
    (entry,) = http.get("/stuntllm/requests").json()["requests"]
    assert entry["path"].endswith("/models/text-embedding-test:predict")
    assert entry["body"] == {
        "instances": [{"content": "first"}, {"content": "second"}],
        "parameters": {"outputDimensionality": 4},
    }


def test_predict_is_billed_by_what_the_test_set(vertex_client: Any, http: httpx.Client) -> None:
    body = {
        "instances": [
            {"content": "first"},
            {"content": f"second {marker(characters=99, tag='p')}"},
        ],
        "parameters": {"outputDimensionality": 4},
    }
    response = http.post(f"{VERTEX}/text-embedding-test:predict", json=body)
    assert response.status_code == 200
    answer = response.json()
    assert answer["metadata"] == {"billableCharacterCount": 99}
    assert [len(item["embeddings"]["values"]) for item in answer["predictions"]] == [4, 4]
    entry = http.get("/stuntllm/requests", params={"tag": "p"}).json()["requests"][0]
    assert entry["usage"]["characters"] == 99
    assert entry["usage"]["input_tokens"] == 10


def test_without_a_test_the_billable_characters_are_the_texts_own(http: httpx.Client) -> None:
    body = {"instances": [{"content": "first"}, {"content": "second"}]}
    answer = http.post(f"{VERTEX}/text-embedding-test:predict", json=body).json()
    assert answer["metadata"] == {"billableCharacterCount": 11}


def test_the_gemini_api_has_no_predict(http: httpx.Client) -> None:
    response = http.post("/v1beta/models/text-embedding-test:predict", json={"instances": []})
    assert response.status_code == 400
    assert "Vertex AI" in response.json()["error"]["message"]
