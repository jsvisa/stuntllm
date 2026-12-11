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
