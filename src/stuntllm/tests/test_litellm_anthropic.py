"""LiteLLM's Anthropic adapter: what it sends upstream and what the client gets back.

Pinned on LiteLLM 1.113.2.
"""

from __future__ import annotations

from stuntllm.tests.litellm_compat import ANTHROPIC, chat, configure, upstream

configure()

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def test_usage_maps_cache_read_into_both_shapes(server_url, registry_server) -> None:
    """One mock number set, one gateway: `prompt_tokens` is the whole prompt, so LiteLLM's
    Anthropic adapter adds the cache read into it (1000 + 300) where the OpenAI adapter keeps
    the provider's own `input_tokens` and details the cache beside it. The details and the
    Anthropic-specific fields carry the same 300 either way."""
    marker = '[[stuntllm:{"input": 1000, "output": 200, "cache_read": 300}]]'
    answer = chat(
        server_url,
        ANTHROPIC,
        max_tokens=256,
        messages=[{"role": "user", "content": f"hi {marker}"}],
    )
    assert answer.usage.prompt_tokens == 1300
    assert answer.usage.completion_tokens == 200
    assert answer.usage.prompt_tokens_details.cached_tokens == 300
    assert answer.usage.cache_read_input_tokens == 300


def test_max_completion_tokens_maps_to_max_tokens(server_url, registry_server) -> None:
    chat(server_url, ANTHROPIC, max_completion_tokens=55)
    body = upstream(registry_server, "messages")
    assert body["max_tokens"] == 55
    assert "max_completion_tokens" not in body


def test_a_missing_max_tokens_is_filled_from_the_model(server_url, registry_server) -> None:
    """Anthropic's API requires `max_tokens`; the gateway fills the model's maximum. The
    number is the gateway's choice, not the client's — a cost and limit relevant fact."""
    chat(server_url, ANTHROPIC)
    body = upstream(registry_server, "messages")
    assert isinstance(body["max_tokens"], int)
    assert body["max_tokens"] > 0


def test_stop_maps_to_stop_sequences(server_url, registry_server) -> None:
    chat(server_url, ANTHROPIC, stop=["END"])
    assert upstream(registry_server, "messages")["stop_sequences"] == ["END"]


def test_tool_choice_required_maps_to_any(server_url, registry_server) -> None:
    chat(server_url, ANTHROPIC, tools=TOOLS, tool_choice="required")
    assert upstream(registry_server, "messages")["tool_choice"] == {"type": "any"}


def test_parallel_tool_calls_maps_to_disable_parallel_tool_use(server_url, registry_server) -> None:
    """OpenAI's `parallel_tool_calls: false` is Anthropic's `disable_parallel_tool_use: true`,
    sent even when the client named no `tool_choice` at all (LiteLLM 1.113.2). An earlier
    probe of ours mistook this for a silent drop; the pin keeps it honest."""
    chat(server_url, ANTHROPIC, tools=TOOLS, parallel_tool_calls=False)
    assert upstream(registry_server, "messages")["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }


def test_a_json_schema_response_format_maps_to_output_format(server_url, registry_server) -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    chat(
        server_url,
        ANTHROPIC,
        response_format={"type": "json_schema", "json_schema": {"name": "r", "schema": schema}},
    )
    body = upstream(registry_server, "messages")
    assert body["output_format"]["type"] == "json_schema"
    # the gateway closes the schema on the way (additionalProperties: False) before sending it
    assert body["output_format"]["schema"]["properties"] == schema["properties"]
    assert body["output_format"]["schema"]["additionalProperties"] is False


def test_a_thinking_budget_reaches_upstream_and_raises_max_tokens(
    server_url, registry_server
) -> None:
    """Anthropic requires `max_tokens` above the thinking budget; when the client names no
    `max_tokens` the gateway invents one. The invented number is pinned as "large enough",
    not to the exact value, which is the cost map's to say."""
    chat(server_url, ANTHROPIC, thinking={"type": "enabled", "budget_tokens": 1024})
    body = upstream(registry_server, "messages")
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert body["max_tokens"] > 1024


def test_reasoning_effort_maps_to_a_thinking_budget(server_url, registry_server) -> None:
    chat(server_url, ANTHROPIC, reasoning_effort="low")
    assert upstream(registry_server, "messages")["thinking"] == {
        "type": "enabled",
        "budget_tokens": 1024,
    }


def test_a_stream_yields_a_usage_chunk_when_asked(server_url, registry_server) -> None:
    """Anthropic reports usage upstream on every answer, yet the gateway only hands the
    client a usage chunk when `include_usage` asks for it — same rule as OpenAI's."""
    chunks = list(
        chat(
            server_url,
            ANTHROPIC,
            max_tokens=64,
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    carried = [chunk for chunk in chunks if getattr(chunk, "usage", None) is not None]
    assert carried
    assert carried[-1].usage.prompt_tokens == 10
