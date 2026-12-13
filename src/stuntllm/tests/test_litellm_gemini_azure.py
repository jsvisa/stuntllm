"""LiteLLM's Gemini and Azure adapters: what they send upstream and what the client gets.

Pinned on LiteLLM 1.113.2. The Gemini pins hold the adapter's `api_base` composition, which
differs from every other provider's: the version segment is the caller's to include. The
Vertex pins show the other Google route and hold it offline (see the section comment).
"""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.tests.litellm_compat import (
    AZURE,
    GEMINI,
    GEMINI_NO_VERSION,
    args,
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


# --- Vertex AI, offline ---
#
# The Vertex adapter authenticates with a google-auth refresh against Google's OAuth
# endpoint before it sends anything. The tests hand it `authorized_user` credentials
# whose `token_uri` points at the mock, and patch `VertexBase.refresh_auth` — the
# adapter's own seam for that refresh — to set a static token instead. A call then
# reaches the mock and nothing else; a version that starts refreshing for real again
# lands its token POST on the mock too and fails here, not on the network.


VERTEX = {
    "model": "vertex_ai/gemini-2.0-flash",
    "api_base": "{url}",
    "vertex_project": "stuntllm-tests",
    "vertex_location": "us-central1",
}
"""The Vertex arguments, with the credentials JSON `vertex_args` adds per call: the
`{url}` in `token_uri` is the mock's, so an actual refresh would land there."""


def vertex_args(url: str, **over: Any) -> dict[str, Any]:
    """One Vertex call's arguments: the provider's, credentials included."""
    return args(
        VERTEX,
        url,
        vertex_credentials={
            "type": "authorized_user",
            "client_id": "stuntllm-tests.apps.googleusercontent.com",
            "client_secret": "stuntllm-tests-secret",
            "refresh_token": "stuntllm-tests-refresh-token",
            "token_uri": f"{url}/token",
        },
        **over,
    )


def static_vertex_token(monkeypatch: Any) -> None:
    """Stand in for the OAuth refresh: the credentials leave with a static token."""
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    def refresh(self: Any, credentials: Any) -> None:
        credentials.token = "stuntllm-fake-token"

    monkeypatch.setattr(VertexBase, "refresh_auth", refresh)


def test_a_vertex_call_reaches_the_publisher_route(
    server_url, registry_server, monkeypatch
) -> None:
    """The project and location travel in the path, the publisher before the model —
    the full Vertex route, composed by the adapter (LiteLLM 1.113.2, and identical on
    the 1.108 LTS line)."""
    static_vertex_token(monkeypatch)
    answer = chat(server_url, vertex_args(server_url))
    assert answer.choices[0].message.content == "ok"
    assert upstream_path(registry_server, "generateContent").endswith(
        "/v1/projects/stuntllm-tests/locations/us-central1"
        "/publishers/google/models/gemini-2.0-flash:generateContent"
    )


def test_vertex_refuses_store_and_prompt_cache_key_until_dropped(
    server_url, registry_server, monkeypatch
) -> None:
    """Vertex takes neither OpenAI's `store` nor its `prompt_cache_key`: the gateway
    refuses in place, none of the request leaving, until `additional_drop_params` names
    them (LiteLLM 1.113.2, and identical on the 1.108 LTS line)."""
    static_vertex_token(monkeypatch)
    provider = vertex_args(server_url)
    for kwargs in ({"store": False}, {"prompt_cache_key": "cache-k1"}):
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            chat(server_url, provider, **kwargs)
        assert next(iter(kwargs)) in str(raised.value)
        assert registry_server.requests() == []
    chat(
        server_url,
        provider,
        store=False,
        prompt_cache_key="cache-k1",
        additional_drop_params=["store", "prompt_cache_key"],
    )
    body = upstream(registry_server, "generateContent")
    assert "store" not in body
    assert "prompt_cache_key" not in body


def test_the_vertex_responses_route_drops_store_but_keeps_the_cache_key_refusal(
    server_url, registry_server, monkeypatch
) -> None:
    """On the Responses route Vertex silently leaves `store` behind — no refusal, no
    field — while `prompt_cache_key` keeps its refusal (LiteLLM 1.113.2, and identical
    on the 1.108 LTS line)."""
    static_vertex_token(monkeypatch)
    litellm.responses(timeout=30, input="hi", store=False, **vertex_args(server_url))
    assert "store" not in upstream(registry_server, "generateContent")
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.responses(
            timeout=30, input="hi", prompt_cache_key="cache-k1", **vertex_args(server_url)
        )
    assert "prompt_cache_key" in str(raised.value)


# --- Azure's reasoning switch and allow-list ---
#
# Observed on LiteLLM 1.113.2 and, identical, on the 1.108 LTS line.


DEEPSEEK_R1 = {"model": "azure/DeepSeek-R1", "api_base": "{url}", "api_key": "x"}
"""A vendor deployment behind Azure's OpenAI route: the route speaks OpenAI, the model
behind the deployment name decides what the parameters mean."""


def test_azure_refuses_reasoning_effort_for_a_deployment_that_takes_none(
    server_url, registry_server
) -> None:
    """`reasoning_effort` is judged per deployment, not per route: a non-OpenAI model on
    Azure's OpenAI route is refused in place, none of the request leaving — until the
    caller allow-lists the name, and then it rides (LiteLLM 1.113.2)."""
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        chat(server_url, DEEPSEEK_R1, reasoning_effort="low")
    assert "reasoning_effort" in str(raised.value)
    assert registry_server.requests() == []
    chat(
        server_url, DEEPSEEK_R1, reasoning_effort="low", allowed_openai_params=["reasoning_effort"]
    )
    assert upstream(registry_server, "deployments")["reasoning_effort"] == "low"


def test_an_allow_listed_thinking_meets_the_sdk_own_signature(server_url, registry_server) -> None:
    """The allow-list opens only the gateway's own check: the typed Azure SDK call behind
    it takes `thinking` for no model at all and refuses the kwarg before any bytes fly —
    a wall the gateway cannot open for the caller (LiteLLM 1.113.2)."""
    with pytest.raises(litellm.APIError) as raised:
        chat(
            server_url,
            DEEPSEEK_R1,
            thinking={"type": "enabled"},
            allowed_openai_params=["thinking"],
        )
    assert "'thinking'" in str(raised.value)
    assert registry_server.requests() == []


def test_azure_carries_store_and_drops_it_when_told(server_url, registry_server) -> None:
    """Azure's route is OpenAI's, so `store` rides verbatim; `additional_drop_params`
    keeps it behind when the caller says so (LiteLLM 1.113.2)."""
    chat(server_url, DEEPSEEK_R1, store=False)
    assert upstream(registry_server, "deployments")["store"] is False
    chat(server_url, DEEPSEEK_R1, store=False, additional_drop_params=["store"])
    assert "store" not in upstream(registry_server, "deployments")
