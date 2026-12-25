"""LiteLLM's Anthropic adapter: what it sends upstream and what the client gets back.

Pinned on LiteLLM 1.113.2.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from stuntllm.tests.litellm_compat import ANTHROPIC, args, chat, configure, litellm, upstream

configure()

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def register(monkeypatch: Any, model: str, **flags: Any) -> None:
    """A cost-map entry for a model the bundled map does not know, carrying the flags the
    gateway reads its judgment from. Undone at the test's end."""
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "max_tokens": 8192,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "litellm_provider": "anthropic",
            "mode": "chat",
            **flags,
        },
    )


def native(url: str, **kwargs: Any) -> Any:
    """One call on the native Messages route, `litellm.anthropic_messages`, which speaks
    Anthropic's own shape instead of translating from Chat Completions."""
    return asyncio.run(
        litellm.anthropic_messages(
            api_base=url,
            api_key="x",
            custom_llm_provider="anthropic",
            messages=[{"role": "user", "content": "hi"}],
            **kwargs,
        )
    )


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


# --- the parameter grid ---
#
# Each row is a behavior of the Anthropic adapter observed on LiteLLM 1.113.2 and,
# identical, on the 1.108 LTS line.


@pytest.mark.parametrize(
    ("kwargs", "key", "expected"),
    [
        pytest.param({"temperature": 0.5}, "temperature", 0.5, id="temperature"),
        pytest.param({"top_p": 0.9}, "top_p", 0.9, id="top_p"),
        pytest.param({"top_k": 5}, "top_k", 5, id="top_k"),
    ],
)
def test_sampling_params_reach_upstream_verbatim(
    server_url, registry_server, kwargs, key, expected
) -> None:
    chat(server_url, ANTHROPIC, max_tokens=64, **kwargs)
    assert upstream(registry_server, "messages")[key] == expected


def test_a_stop_string_becomes_a_one_element_list(server_url, registry_server) -> None:
    chat(server_url, ANTHROPIC, max_tokens=64, stop="END")
    assert upstream(registry_server, "messages")["stop_sequences"] == ["END"]


@pytest.mark.parametrize(
    ("kwargs", "unsupported"),
    [
        pytest.param({"presence_penalty": 0.3}, "presence_penalty", id="presence-penalty"),
        pytest.param({"frequency_penalty": 0.2}, "frequency_penalty", id="frequency-penalty"),
        pytest.param({"seed": 42}, "seed", id="seed"),
    ],
)
def test_params_anthropic_does_not_take_are_refused(
    server_url, registry_server, kwargs, unsupported
) -> None:
    """`drop_params` is off, so the gateway refuses in place rather than deciding behind
    the caller's back; no request leaves (LiteLLM 1.113.2)."""
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        chat(server_url, ANTHROPIC, max_tokens=64, **kwargs)
    assert unsupported in str(raised.value)
    assert registry_server.requests() == []


def test_a_system_message_is_lifted_to_the_system_field(server_url, registry_server) -> None:
    """Messages API has no `system` role: the gateway lifts it to the top-level `system`
    list and the conversation keeps only non-system messages (LiteLLM 1.113.2)."""
    chat(
        server_url,
        ANTHROPIC,
        max_tokens=64,
        messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
    )
    body = upstream(registry_server, "messages")
    assert body["system"] == [{"type": "text", "text": "be brief"}]
    assert [message["role"] for message in body["messages"]] == ["user"]


def test_a_tool_definition_becomes_a_custom_tool(server_url, registry_server) -> None:
    """The function-shaped definition goes upstream as Anthropic's `custom` tool, with the
    JSON schema in `input_schema` (LiteLLM 1.113.2)."""
    chat(server_url, ANTHROPIC, max_tokens=64, tools=TOOLS)
    assert upstream(registry_server, "messages")["tools"] == [
        {"type": "custom", "name": "f", "input_schema": {"type": "object", "properties": {}}}
    ]


def test_a_tool_choice_of_none_is_served(server_url, registry_server) -> None:
    chat(server_url, ANTHROPIC, max_tokens=64, tools=TOOLS, tool_choice="none")
    assert upstream(registry_server, "messages")["tool_choice"] == {"type": "none"}


def test_a_named_tool_choice_carries_the_name(server_url, registry_server) -> None:
    choice = {"type": "function", "function": {"name": "f"}}
    chat(server_url, ANTHROPIC, max_tokens=64, tools=TOOLS, tool_choice=choice)
    assert upstream(registry_server, "messages")["tool_choice"] == {"type": "tool", "name": "f"}


def test_an_image_part_becomes_a_base64_source(server_url, registry_server) -> None:
    """The OpenAI-shaped image part the client names becomes Anthropic's `image` block;
    the bytes themselves are the mock's file reference, not base64 (LiteLLM 1.113.2)."""
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
        "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    marker = '[[stuntllm:{"input": 60, "image_tokens": 50, "tag": "img"}]]'
    chat(
        server_url,
        ANTHROPIC,
        max_tokens=64,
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
    content = upstream(registry_server, "messages")["messages"][0]["content"]
    assert content[1] == {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": {"content_type": "image/png", "size": 70},
        },
    }
    entry = registry_server.requests(tag="img")[-1]
    assert entry["usage"]["input_tokens"] == 60


def test_a_cache_control_block_reaches_upstream_untouched(server_url, registry_server) -> None:
    """The prompt-caching mark travels as the block's `cache_control`, the bytes of the
    directive beside it (LiteLLM 1.113.2)."""
    chat(
        server_url,
        ANTHROPIC,
        max_tokens=64,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": '[[stuntllm:{"cache_read": 300}]]'},
                ],
            }
        ],
    )
    content = upstream(registry_server, "messages")["messages"][0]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize(
    ("effort", "max_tokens", "budget"),
    [
        pytest.param("low", 2048, 1024, id="low"),
        pytest.param("medium", 2048, 2048, id="medium"),
        pytest.param("high", 4096, 4096, id="high"),
    ],
)
def test_reasoning_effort_maps_to_a_thinking_budget(
    server_url, registry_server, effort, max_tokens, budget
) -> None:
    """The effort names a budget: `low` caps at 1024 regardless, `medium` at 2048, and
    `high` takes the client's `max_tokens` as the budget (LiteLLM 1.113.2)."""
    chat(server_url, ANTHROPIC, max_tokens=max_tokens, reasoning_effort=effort)
    body = upstream(registry_server, "messages")
    assert body["thinking"] == {"type": "enabled", "budget_tokens": budget}


def test_a_tool_conversation_becomes_tool_use_and_tool_result(server_url, registry_server) -> None:
    """The call arrives as an assistant `tool_use` block, the result as a user
    `tool_result` one (LiteLLM 1.113.2)."""
    chat(
        server_url,
        ANTHROPIC,
        max_tokens=64,
        tools=TOOLS,
        messages=[
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"a": 1}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "the answer"},
        ],
    )
    body = upstream(registry_server, "messages")
    assert body["messages"][1]["content"] == [
        {"type": "tool_use", "id": "call_1", "name": "f", "input": {"a": 1}}
    ]
    assert body["messages"][2]["role"] == "user"
    assert body["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "the answer"}
    ]


@pytest.mark.parametrize(
    ("fault", "detail"),
    [
        pytest.param("500", "api_error", id="500"),
        pytest.param("529", "overloaded_error", id="529"),
    ],
)
def test_fault_statuses_map_to_internal_server_error(
    server_url, registry_server, fault, detail
) -> None:
    """Both a server error and an overload come back `InternalServerError`, the body
    carrying Anthropic's own error type (LiteLLM 1.113.2)."""
    messages = [
        {
            "role": "user",
            "content": f'hi [[stuntllm:{{"fault": "{fault}", "tag": "f-{detail}"}}]]',
        }
    ]
    with pytest.raises(litellm.InternalServerError):
        chat(server_url, ANTHROPIC, max_tokens=64, messages=messages)


# --- adaptive thinking and output_config ---
#
# `thinking.type="adaptive"` and `output_config.effort` are the same dial named twice:
# the adaptive call is what a model that thinks on its own terms takes, the effort object
# what Anthropic's newer reference spells. The Chat Completions route judges the first
# against the cost map and carries the second verbatim; the native Messages route gates
# both by the same capability, stripping them silently for a model the map does not vouch
# for and translating both for a merely reasoning-capable one. Observed on LiteLLM
# 1.113.2 and, identical, on the 1.108 LTS line.


def test_adaptive_thinking_needs_a_model_the_map_vouches_for(server_url, registry_server) -> None:
    """`thinking` rides only for a model the cost map vouches as reasoning-capable. A
    model the map does not know is refused in place, none of the request leaving — with
    `drop_params` off the caller decides (LiteLLM 1.113.2)."""
    unknown = {**ANTHROPIC, "model": "anthropic/custom-unmapped"}
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        chat(server_url, unknown, max_tokens=2048, thinking={"type": "adaptive"})
    assert "thinking" in str(raised.value)
    assert registry_server.requests() == []


def test_an_adaptive_thinking_call_travels_verbatim(
    server_url, registry_server, monkeypatch
) -> None:
    """`supports_adaptive_thinking` in the map: the client's `adaptive` reaches the
    Messages route exactly as the client named it (LiteLLM 1.113.2)."""
    register(monkeypatch, "custom-adaptive", supports_adaptive_thinking=True)
    chat(
        server_url,
        {**ANTHROPIC, "model": "anthropic/custom-adaptive"},
        max_tokens=2048,
        thinking={"type": "adaptive"},
    )
    assert upstream(registry_server, "messages")["thinking"] == {"type": "adaptive"}


def test_a_legacy_thinking_model_gets_the_adaptive_call_translated(
    server_url, registry_server, monkeypatch
) -> None:
    """A model the map vouches only as reasoning-capable takes `enabled` with a budget:
    the gateway translates, spending all but one `max_tokens` token. A budget too small
    to think in is dropped silently — the request still goes, without `thinking`
    (LiteLLM 1.113.2)."""
    register(monkeypatch, "custom-legacy", supports_reasoning=True)
    provider = {**ANTHROPIC, "model": "anthropic/custom-legacy"}
    chat(server_url, provider, max_tokens=2048, thinking={"type": "adaptive"})
    assert upstream(registry_server, "messages")["thinking"] == {
        "type": "enabled",
        "budget_tokens": 2047,
    }
    chat(server_url, provider, max_tokens=64, thinking={"type": "adaptive"})
    assert "thinking" not in upstream(registry_server, "messages")


def test_an_output_config_effort_reaches_upstream_verbatim(server_url, registry_server) -> None:
    """`output_config.effort` is Anthropic's per-message effort: the gateway carries the
    object whole for the model to judge — no cost-map lookup, no translation
    (LiteLLM 1.113.2)."""
    chat(server_url, ANTHROPIC, max_tokens=2048, output_config={"effort": "medium"})
    assert upstream(registry_server, "messages")["output_config"] == {"effort": "medium"}


def test_an_effort_outside_the_ladder_is_refused_before_any_request(
    server_url, registry_server
) -> None:
    """The Chat Completions route checks the effort ladder itself: a name outside it is a
    local refusal naming the five levels, none of the request leaving (LiteLLM 1.113.2)."""
    with pytest.raises(litellm.BadRequestError) as raised:
        chat(server_url, ANTHROPIC, max_tokens=2048, output_config={"effort": "bogus"})
    assert "'bogus'" in str(raised.value)
    assert registry_server.requests() == []


def test_the_native_route_carries_adaptive_thinking_and_effort_verbatim(
    server_url, registry_server, monkeypatch
) -> None:
    """The native Messages route passes both spellings of the dial through untouched:
    the client's `adaptive` and the effort object reach Anthropic's route as named
    (LiteLLM 1.113.2)."""
    register(monkeypatch, "custom-adaptive", supports_adaptive_thinking=True)
    native(
        server_url,
        model="custom-adaptive",
        max_tokens=2048,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
    )
    body = upstream(registry_server, "messages")
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}


def test_the_native_route_translates_for_a_legacy_model_too(
    server_url, registry_server, monkeypatch
) -> None:
    """The same translation the Chat Completions route does, on the native one: a model
    vouched only as reasoning-capable gets `enabled` with the whole budget but one token
    (LiteLLM 1.113.2)."""
    register(monkeypatch, "custom-legacy", supports_reasoning=True)
    native(server_url, model="custom-legacy", max_tokens=2048, thinking={"type": "adaptive"})
    assert upstream(registry_server, "messages")["thinking"] == {
        "type": "enabled",
        "budget_tokens": 2047,
    }


def test_the_native_route_strips_the_dial_for_a_model_the_map_does_not_vouch_for(
    server_url, registry_server
) -> None:
    """A model the map does not vouch for loses both spellings of the dial without a
    word: the call succeeds, and the body reaching Anthropic carries neither the
    adaptive `thinking` nor the effort object — alone or together — where the Chat
    Completions route refuses the same call. Only the adaptive spelling is gated: the
    classic `enabled` with an explicit budget rides untouched (LiteLLM 1.113.2, and
    identical on the 1.108 LTS line)."""
    native(
        server_url,
        model="custom-unmapped",
        max_tokens=2048,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
    )
    body = upstream(registry_server, "messages")
    assert "thinking" not in body
    assert "output_config" not in body
    native(server_url, model="custom-unmapped", max_tokens=2048, thinking={"type": "adaptive"})
    assert "thinking" not in upstream(registry_server, "messages")
    native(server_url, model="custom-unmapped", max_tokens=2048, output_config={"effort": "medium"})
    body = upstream(registry_server, "messages")
    assert "output_config" not in body
    assert "thinking" not in body
    budget = {"type": "enabled", "budget_tokens": 1024}
    native(server_url, model="custom-unmapped", max_tokens=2048, thinking=budget)
    assert upstream(registry_server, "messages")["thinking"] == budget


def test_the_native_route_translates_the_effort_object_for_a_legacy_model_too(
    server_url, registry_server, monkeypatch
) -> None:
    """The effort object is a spelling of the dial, and on the native route the same
    translation catches it: a model vouched only as reasoning-capable gets `enabled`
    with the whole budget but one token and no `output_config` — where the Chat
    Completions route carries the object verbatim. Both spellings together translate
    once, not twice (LiteLLM 1.113.2, and identical on the 1.108 LTS line)."""
    register(monkeypatch, "custom-legacy", supports_reasoning=True)
    native(server_url, model="custom-legacy", max_tokens=2048, output_config={"effort": "medium"})
    body = upstream(registry_server, "messages")
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2047}
    assert "output_config" not in body
    native(
        server_url,
        model="custom-legacy",
        max_tokens=2048,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
    )
    body = upstream(registry_server, "messages")
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2047}
    assert "output_config" not in body


def test_the_native_route_checks_no_effort_ladder(server_url, registry_server, monkeypatch) -> None:
    """The native route skips the gateway's effort check: a name outside the ladder rides
    to Anthropic, whose request schema refuses it — here the mock's, in Anthropic's own
    words (LiteLLM 1.113.2)."""
    register(monkeypatch, "custom-adaptive", supports_adaptive_thinking=True)
    with pytest.raises(litellm.BadRequestError) as raised:
        native(
            server_url, model="custom-adaptive", max_tokens=2048, output_config={"effort": "bogus"}
        )
    assert "effort" in str(raised.value)


def test_store_and_prompt_cache_key_are_refused_and_can_be_dropped(
    server_url, registry_server
) -> None:
    """Anthropic's Messages route takes neither OpenAI's `store` nor its
    `prompt_cache_key`, on the known model and on one the map does not know alike: with
    `drop_params` off the gateway refuses in place, none of the request leaving; named
    in `additional_drop_params` they stay behind and the call goes out (LiteLLM 1.113.2,
    and identical on the 1.108 LTS line)."""
    unmapped = {**ANTHROPIC, "model": "anthropic/custom-unmapped"}
    for provider in (ANTHROPIC, unmapped):
        for kwargs in ({"store": False}, {"prompt_cache_key": "cache-k1"}):
            with pytest.raises(litellm.UnsupportedParamsError) as raised:
                chat(server_url, provider, **kwargs)
            assert next(iter(kwargs)) in str(raised.value)
    assert registry_server.requests() == []
    for provider in (ANTHROPIC, unmapped):
        chat(
            server_url,
            provider,
            store=False,
            prompt_cache_key="cache-k1",
            additional_drop_params=["store", "prompt_cache_key"],
        )
        body = upstream(registry_server, "messages")
        assert "store" not in body
        assert "prompt_cache_key" not in body


def test_the_responses_route_drops_store_but_keeps_the_cache_key_refusal(
    server_url, registry_server
) -> None:
    """On the Responses route the Messages adapter silently leaves `store` behind — no
    refusal, no field, no word to the caller — while `prompt_cache_key` keeps its
    refusal until `additional_drop_params` names it (LiteLLM 1.113.2, and identical on
    the 1.108 LTS line)."""
    litellm.responses(timeout=30, input="hi", store=False, **args(ANTHROPIC, server_url))
    assert "store" not in upstream(registry_server, "messages")
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.responses(
            timeout=30, input="hi", prompt_cache_key="cache-k1", **args(ANTHROPIC, server_url)
        )
    assert "prompt_cache_key" in str(raised.value)
    litellm.responses(
        timeout=30,
        input="hi",
        prompt_cache_key="cache-k1",
        additional_drop_params=["prompt_cache_key"],
        **args(ANTHROPIC, server_url),
    )
    assert "prompt_cache_key" not in upstream(registry_server, "messages")


SYSTEM_TURN = [{"role": "user", "content": "hi"}, {"role": "system", "content": "be brief"}]
"""A mid-conversation system message, as an OpenAI or an Anthropic client writes it."""


def test_a_system_turn_stays_one_for_a_model_that_takes_it(server_url, registry_server) -> None:
    """A model the cost map marks `supports_mid_conversation_system` keeps the turn where the
    client put it (observed on LiteLLM 1.108.21 and 1.113.2)."""
    chat(server_url, ANTHROPIC, model="anthropic/claude-opus-5-5", messages=list(SYSTEM_TURN))
    body = upstream(registry_server, "messages")
    assert [turn["role"] for turn in body["messages"]] == ["user", "system"]
    assert "system" not in body


def test_a_system_turn_is_folded_into_the_user_turn_for_the_rest(
    server_url, registry_server
) -> None:
    """For any other model the gateway does not send the turn: its text moves into the user
    turn behind a note of the gateway's own, so upstream reads it with a user's authority
    (LiteLLM 1.108.21 and 1.113.2)."""
    chat(server_url, ANTHROPIC, messages=list(SYSTEM_TURN))
    (turn,) = upstream(registry_server, "messages")["messages"]
    assert turn["role"] == "user"
    assert [block["text"] for block in turn["content"]][-1] == "be brief"


def test_the_native_route_sends_a_system_turn_as_it_is(server_url, registry_server) -> None:
    """Whatever the cost map says of the model: a model that takes none answers 400
    (LiteLLM 1.108.21 and 1.113.2)."""
    asyncio.run(
        litellm.anthropic_messages(
            api_base=server_url,
            api_key="x",
            custom_llm_provider="anthropic",
            model="claude-sonnet-4-6",
            messages=list(SYSTEM_TURN),
            max_tokens=16,
        )
    )
    assert upstream(registry_server, "messages")["messages"] == SYSTEM_TURN


EDITS = {
    "edits": [
        {
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens", "value": 1},
            "keep": {"type": "tool_uses", "value": 0},
        }
    ]
}
ANSWERED_CALL = [
    {"role": "user", "content": "go"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ],
    },
    {"role": "tool", "tool_call_id": "toolu_1", "content": "x" * 400},
]


def test_context_management_travels_with_its_beta(server_url, registry_server) -> None:
    """The gateway adds the beta itself and hands the applied edits back beside the message,
    in `provider_specific_fields` (LiteLLM 1.108.21 and 1.113.2)."""
    answer = chat(
        server_url, ANTHROPIC, messages=ANSWERED_CALL, tools=TOOLS, context_management=EDITS
    )
    entry = registry_server.requests()[-1]
    assert entry["headers"]["anthropic-beta"] == "context-management-2025-06-27"
    assert entry["body"]["context_management"] == EDITS
    fields = answer.choices[0].message.provider_specific_fields
    [done] = fields["context_management"]["applied_edits"]
    assert done["cleared_tool_uses"] == 1


def test_the_native_route_adds_the_compaction_beta(server_url, registry_server) -> None:
    """LiteLLM 1.108.21 and 1.113.2."""
    edits = {"edits": [{"type": "compact_20260112"}]}
    answer = native(server_url, model="claude-sonnet-4-6", max_tokens=16, context_management=edits)
    entry = registry_server.requests()[-1]
    assert entry["headers"]["anthropic-beta"] == "compact-2026-01-12"
    assert answer["context_management"] == {"applied_edits": []}
