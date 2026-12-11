"""LiteLLM's OpenAI adapter: what it sends upstream and what the client gets back.

Pinned on LiteLLM 1.113.2. The OpenAI routes here are the `openai/` prefix's, which the
gateway also serves to every OpenAI-compatible provider.
"""

from __future__ import annotations

import pytest

from stuntllm.tests.litellm_compat import (
    ANTHROPIC,
    O_SERIES,
    OPENAI,
    chat,
    configure,
    litellm,
    upstream,
)

configure()


def test_a_completion_comes_back_with_the_scripted_text_and_usage(
    server_url, registry_server
) -> None:
    marker = '[[stuntllm:{"input": 1000, "output": 200, "cache_read": 300, "text": "Hello!"}]]'
    answer = chat(server_url, OPENAI, messages=[{"role": "user", "content": f"hi {marker}"}])
    assert answer.choices[0].message.content == "Hello!"
    assert answer.usage.prompt_tokens == 1000
    assert answer.usage.completion_tokens == 200
    assert answer.usage.prompt_tokens_details.cached_tokens == 300


def test_max_completion_tokens_reaches_upstream_verbatim(server_url, registry_server) -> None:
    chat(server_url, OPENAI, max_completion_tokens=77)
    assert upstream(registry_server, "chat/completions")["max_completion_tokens"] == 77


def test_max_tokens_reaches_upstream_verbatim(server_url, registry_server) -> None:
    chat(server_url, OPENAI, max_tokens=88)
    assert upstream(registry_server, "chat/completions")["max_tokens"] == 88


def test_an_o_series_model_gets_max_tokens_renamed(server_url, registry_server) -> None:
    """OpenAI's reasoning models want `max_completion_tokens`; the gateway renames for them."""
    chat(server_url, O_SERIES, max_tokens=64)
    body = upstream(registry_server, "chat/completions")
    assert body["max_completion_tokens"] == 64
    assert "max_tokens" not in body


def test_provider_specific_params_pass_through_verbatim(server_url, registry_server) -> None:
    """LiteLLM's documented design: a param it does not know is treated as provider-specific
    and sent in the body (https://docs.litellm.ai/docs/completion/provider_specific_params).

    The mock answers any body, so the call succeeds here; api.openai.com would answer 400
    `Unrecognized request argument supplied`. A gateway that lets clients choose parameters
    must filter them before LiteLLM sees them (`drop_params`, `additional_drop_params`,
    `extra_body.allowed_openai_params`). This pin fails when LiteLLM starts validating, so
    the gateway's own filtering can be relaxed in step.
    """
    chat(server_url, OPENAI, top_k=40, my_weird_param={"x": 1})
    body = upstream(registry_server, "chat/completions")
    assert body["top_k"] == 40
    assert body["my_weird_param"] == {"x": 1}


def test_a_stream_ends_with_a_usage_chunk_when_asked(server_url, registry_server) -> None:
    chunks = list(chat(server_url, OPENAI, stream=True, stream_options={"include_usage": True}))
    carried = [chunk for chunk in chunks if getattr(chunk, "usage", None) is not None]
    assert carried, "no chunk carried usage"
    assert carried[-1].usage.prompt_tokens == 10
    text = "".join(c.choices[0].delta.content or "" for c in chunks if getattr(c, "choices", None))
    assert text == "ok"


def test_a_429_fault_maps_to_rate_limit_error(server_url, registry_server) -> None:
    marker = '[[stuntllm:{"fault": "429", "retry_after": 7}]]'
    with pytest.raises(litellm.RateLimitError):
        chat(server_url, OPENAI, messages=[{"role": "user", "content": f"hi {marker}"}])
    entry = [e for e in registry_server.requests() if "chat/completions" in e["path"]][-1]
    assert entry["status"] == 429


def test_scripted_tool_calls_reach_the_client(server_url, registry_server) -> None:
    marker = '[[stuntllm:{"tool_calls": [{"name": "get_weather", "input": {"city": "SF"}}]}]]'
    answer = chat(server_url, OPENAI, messages=[{"role": "user", "content": f"hi {marker}"}])
    calls = answer.choices[0].message.tool_calls
    assert calls is not None
    assert calls[0].function.name == "get_weather"
    assert calls[0].function.arguments == '{"city":"SF"}'


def test_the_log_never_holds_the_credential(server_url, registry_server) -> None:
    """The gateway's key is the mock's business only: headers are redacted on the way in."""
    chat(server_url, OPENAI)
    for entry in registry_server.requests():
        assert entry["headers"].get("authorization") == "<redacted>"
        assert entry["headers"].get("x-api-key") != "x"


def test_the_anthropic_route_still_works_beside_the_openai_one(server_url, registry_server) -> None:
    """One mock, two protocols: the gateway's two upstreams do not disturb each other."""
    openai_answer = chat(server_url, OPENAI)
    anthropic_answer = chat(server_url, ANTHROPIC)
    assert openai_answer.choices[0].message.content == "ok"
    assert anthropic_answer.choices[0].message.content == "ok"
