"""LiteLLM's Gemini and Azure adapters: what they send upstream and what the client gets.

Pinned on LiteLLM 1.113.2. The Gemini pins hold the adapter's `api_base` composition, which
differs from every other provider's: the version segment is the caller's to include.
"""

from __future__ import annotations

import pytest

from stuntllm.tests.litellm_compat import (
    AZURE,
    GEMINI,
    GEMINI_NO_VERSION,
    chat,
    configure,
    litellm,
    upstream,
    upstream_path,
)

configure()

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def test_an_api_base_without_the_version_segment_is_404(server_url, registry_server) -> None:
    """LiteLLM appends `models/{model}:generateContent` to `api_base` with no `/v1beta` of
    its own, so a base of the form the other providers take answers Google's 404. The pin
    says the composition is still so; whoever changes the adapter side changes this test."""
    with pytest.raises(litellm.NotFoundError):
        chat(server_url, GEMINI_NO_VERSION)
    assert upstream_path(registry_server, "generateContent").endswith(
        "/models/gemini-2.0-flash:generateContent"
    )


def test_an_api_base_with_v1beta_reaches_the_mock(server_url, registry_server) -> None:
    answer = chat(server_url, GEMINI)
    assert answer.choices[0].message.content == "ok"
    assert upstream_path(registry_server, "generateContent").endswith(
        "/v1beta/models/gemini-2.0-flash:generateContent"
    )


def test_max_completion_tokens_maps_to_max_output_tokens(server_url, registry_server) -> None:
    chat(server_url, GEMINI, max_completion_tokens=55)
    config = upstream(registry_server, "generateContent")["generationConfig"]
    assert config["max_output_tokens"] == 55


def test_stop_maps_to_stop_sequences(server_url, registry_server) -> None:
    chat(server_url, GEMINI, stop=["END"])
    config = upstream(registry_server, "generateContent")["generationConfig"]
    assert config["stop_sequences"] == ["END"]


def test_n_maps_to_the_candidate_count(server_url, registry_server) -> None:
    chat(server_url, GEMINI, n=2)
    assert upstream(registry_server, "generateContent")["generationConfig"]["candidate_count"] == 2


def test_azure_serves_the_deployment_path_with_an_api_version(server_url, registry_server) -> None:
    answer = chat(server_url, AZURE)
    assert answer.choices[0].message.content == "ok"
    path = upstream_path(registry_server, "deployments")
    assert path == "/openai/deployments/gpt-4o/chat/completions"


def test_azure_passes_max_completion_tokens_and_seed_through(server_url, registry_server) -> None:
    chat(server_url, AZURE, max_completion_tokens=55, seed=42)
    body = upstream(registry_server, "deployments")
    assert body["max_completion_tokens"] == 55
    assert body["seed"] == 42


# --- the parameter grid ---
#
# Each row is a behavior observed on LiteLLM 1.113.2 and, identical, on the 1.108 LTS line.


@pytest.mark.parametrize(
    ("kwargs", "key", "expected"),
    [
        pytest.param({"temperature": 0.5}, "temperature", 0.5, id="temperature"),
        pytest.param({"top_k": 5}, "top_k", 5, id="top_k-keeps-its-snake-case"),
        pytest.param({"seed": 42}, "seed", 42, id="seed"),
        pytest.param({"stop": "END"}, "stop_sequences", ["END"], id="stop-as-string"),
    ],
)
def test_generation_config_params_reach_upstream(
    server_url, registry_server, kwargs, key, expected
) -> None:
    chat(server_url, GEMINI, **kwargs)
    assert upstream(registry_server, "generateContent")["generationConfig"][key] == expected


def test_safety_settings_reach_upstream_verbatim(server_url, registry_server) -> None:
    settings = [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}]
    chat(server_url, GEMINI, safety_settings=settings)
    assert upstream(registry_server, "generateContent")["safetySettings"] == settings


def test_a_json_object_format_becomes_the_mime_type(server_url, registry_server) -> None:
    chat(server_url, GEMINI, response_format={"type": "json_object"})
    config = upstream(registry_server, "generateContent")["generationConfig"]
    assert config["response_mime_type"] == "application/json"


def test_a_json_schema_format_becomes_mime_type_and_schema(server_url, registry_server) -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    chat(
        server_url,
        GEMINI,
        response_format={"type": "json_schema", "json_schema": {"name": "r", "schema": schema}},
    )
    config = upstream(registry_server, "generateContent")["generationConfig"]
    assert config["response_mime_type"] == "application/json"
    assert config["response_json_schema"] == schema


def test_a_system_message_is_merged_into_the_first_user_content(
    server_url, registry_server
) -> None:
    """The API's `systemInstruction` is left unused: the gateway merges the system text
    into the first user turn's parts, so `role` is the user's (LiteLLM 1.113.2)."""
    chat(
        server_url,
        GEMINI,
        messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
    )
    body = upstream(registry_server, "generateContent")
    assert body["contents"][0]["role"] == "user"
    assert body["contents"][0]["parts"][0] == {"text": "be brief"}
    assert "systemInstruction" not in body


def test_an_image_part_becomes_inline_data_with_its_own_tokens(server_url, registry_server) -> None:
    """The image travels as an `inline_data` part whose data is the mock's file reference,
    and Gemini's usage reports the image tokens apart from the text ones (1.113.2)."""
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
        "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    marker = '[[stuntllm:{"input": 60, "image_tokens": 50, "tag": "img"}]]'
    answer = chat(
        server_url,
        GEMINI,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
                    {"type": "text", "text": marker},
                ],
            }
        ],
    )
    parts = upstream(registry_server, "generateContent")["contents"][0]["parts"]
    assert parts[1] == {
        "inline_data": {
            "data": {"content_type": "image/png", "size": 70},
            "mime_type": "image/png",
        }
    }
    entry = registry_server.requests(tag="img")[-1]
    assert entry["usage"]["input_tokens"] == 60
    assert entry["usage"]["image_tokens"] == 50
    assert answer.usage.prompt_tokens_details.image_tokens == 50


def test_a_candidate_count_of_two_still_hands_back_one_choice(server_url, registry_server) -> None:
    """`candidate_count` goes upstream, yet the gateway hands the client a single choice:
    it does not turn the candidates back into choices (LiteLLM 1.113.2)."""
    answer = chat(server_url, GEMINI, n=2)
    assert upstream(registry_server, "generateContent")["generationConfig"]["candidate_count"] == 2
    assert len(answer.choices) == 1


def test_a_rate_limit_fault_is_a_rate_limit_error(server_url, registry_server) -> None:
    messages = [{"role": "user", "content": 'hi [[stuntllm:{"fault": "429", "tag": "rl"}]]'}]
    with pytest.raises(litellm.RateLimitError):
        chat(server_url, GEMINI, messages=messages)


@pytest.mark.parametrize(
    ("kwargs", "key", "expected"),
    [
        pytest.param({"temperature": 0.5}, "temperature", 0.5, id="temperature"),
        pytest.param({"presence_penalty": 0.3}, "presence_penalty", 0.3, id="presence_penalty"),
        pytest.param({"frequency_penalty": 0.2}, "frequency_penalty", 0.2, id="frequency_penalty"),
        pytest.param(
            {"response_format": {"type": "json_object"}},
            "response_format",
            {"type": "json_object"},
            id="response-format",
        ),
        pytest.param(
            {"tool_choice": "required", "tools": TOOLS},
            "tool_choice",
            "required",
            id="tool-choice-required",
        ),
        pytest.param({"n": 2}, "n", 2, id="n"),
    ],
)
def test_azure_params_reach_upstream_verbatim(
    server_url, registry_server, kwargs, key, expected
) -> None:
    """Azure's route is the OpenAI one behind the deployment path: the same parameters
    travel unchanged (LiteLLM 1.113.2)."""
    chat(server_url, AZURE, **kwargs)
    assert upstream(registry_server, "deployments")[key] == expected
