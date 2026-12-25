"""Anthropic's official SDK as the client: an answer is right only if the SDK parses it."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx
import pytest
from anthropic import Anthropic

MODEL = "claude-test"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> list[dict[str, Any]]:
    return [{"role": "user", "content": f"hello {marker(**directive)}"}]


def test_message(anthropic_client: Anthropic) -> None:
    message = anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=ask())
    assert message.type == "message"
    assert message.role == "assistant"
    assert message.model == MODEL
    assert message.id.startswith("msg_")
    assert [(block.type, block.text) for block in message.content if block.type == "text"] == [
        ("text", "ok")
    ]
    assert message.stop_reason == "end_turn"
    assert message.stop_sequence is None


def test_every_usage_field(anthropic_client: Anthropic) -> None:
    message = anthropic_client.messages.create(
        model=MODEL,
        max_tokens=64,
        messages=ask(input=1000, output=200, cache_read=300, cache_write=400),
    )
    assert message.usage.input_tokens == 1000
    assert message.usage.output_tokens == 200
    assert message.usage.cache_read_input_tokens == 300
    assert message.usage.cache_creation_input_tokens == 400


def test_the_default_answer_carries_the_default_usage(anthropic_client: Anthropic) -> None:
    message = anthropic_client.messages.create(
        model=MODEL, max_tokens=64, messages=[{"role": "user", "content": "no directive"}]
    )
    assert (message.usage.input_tokens, message.usage.output_tokens) == (10, 5)


def test_stream(anthropic_client: Anthropic) -> None:
    with anthropic_client.messages.stream(
        model=MODEL,
        max_tokens=64,
        messages=ask(text="Hello there", input=7, output=2),
    ) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
        request_id = stream.request_id
    assert text == "Hello there"
    assert final.content[0].text == "Hello there"  # type: ignore[union-attr]
    assert final.stop_reason == "end_turn"
    assert (final.usage.input_tokens, final.usage.output_tokens) == (7, 2)
    assert request_id is not None
    assert request_id.startswith("req_")


def test_stream_events_in_order(anthropic_client: Anthropic) -> None:
    with anthropic_client.messages.stream(
        model=MODEL, max_tokens=64, messages=ask(text="Hi there")
    ) as stream:
        seen = [event.type for event in stream]  # type: ignore[union-attr]
    # The SDK keeps the `ping` events to itself and yields a `text` event after each delta.
    assert seen == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "text",
        "content_block_delta",
        "text",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]


def test_text_arrives_in_more_than_one_delta(anthropic_client: Anthropic) -> None:
    with anthropic_client.messages.stream(
        model=MODEL, max_tokens=64, messages=ask(text="abcdefghijkl")
    ) as stream:
        deltas = [
            event.delta.text
            for event in stream
            if event.type == "content_block_delta" and event.delta.type == "text_delta"
        ]
    assert deltas == ["abcd", "efgh", "ijkl"]


def test_tool_call(anthropic_client: Anthropic) -> None:
    tools = [
        {
            "name": "get_weather",
            "description": "Get the weather of a city",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    call = {"name": "get_weather", "input": {"city": "Paris", "days": 3}}
    message = anthropic_client.messages.create(
        model=MODEL, max_tokens=64, messages=ask(text="", tool_calls=[call]), tools=tools
    )
    assert message.stop_reason == "tool_use"
    block = message.content[0]
    assert block.type == "tool_use"
    assert block.id.startswith("toolu_")  # type: ignore[union-attr]
    assert (block.name, block.input) == ("get_weather", {"city": "Paris", "days": 3})  # type: ignore[union-attr,tuple]


def test_tool_call_in_a_stream_with_its_arguments_split(anthropic_client: Anthropic) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    with anthropic_client.messages.stream(
        model=MODEL, max_tokens=64, messages=ask(text="", tool_calls=[call])
    ) as stream:
        final = stream.get_final_message()
    assert final.stop_reason == "tool_use"
    block = final.content[0]
    assert (block.type, block.name, block.input) == (  # type: ignore[union-attr,tuple]
        "tool_use",
        "get_weather",
        {"city": "Paris"},
    )


def test_thinking_block_only_when_the_request_enabled_thinking(anthropic_client: Anthropic) -> None:
    asked = ask(thinking="first the weather", text="calling")
    with anthropic_client.messages.stream(
        model=MODEL,
        max_tokens=2048,
        messages=asked,
        thinking={"type": "enabled", "budget_tokens": 1024},
    ) as stream:
        final = stream.get_final_message()
    assert [block.type for block in final.content] == ["thinking", "text"]
    assert final.content[0].thinking == "first the weather"  # type: ignore[union-attr]
    assert final.content[0].signature  # type: ignore[union-attr]

    plain = anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=asked)
    assert [block.type for block in plain.content] == ["text"]


def test_count_tokens(anthropic_client: Anthropic) -> None:
    counted = anthropic_client.messages.count_tokens(model=MODEL, messages=ask(input=21))
    assert counted.input_tokens == 21


def test_rate_limit(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.RateLimitError) as caught:
        anthropic_client.messages.create(
            model=MODEL, max_tokens=64, messages=ask(fault="429", retry_after=0)
        )
    assert caught.value.status_code == 429
    assert caught.value.body["error"]["type"] == "rate_limit_error"


def test_overloaded(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.OverloadedError) as caught:
        anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=ask(fault="529"))
    assert caught.value.status_code == 529


def test_server_error(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.InternalServerError) as caught:
        anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=ask(fault="500"))
    assert caught.value.status_code == 500


def test_context_too_long(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.BadRequestError) as caught:
        anthropic_client.messages.create(
            model=MODEL, max_tokens=64, messages=ask(fault="context_too_long")
        )
    assert caught.value.status_code == 400
    assert "too long" in caught.value.message


def test_content_filter_is_a_refusal(anthropic_client: Anthropic) -> None:
    message = anthropic_client.messages.create(
        model=MODEL, max_tokens=64, messages=ask(text="No", fault="content_filter")
    )
    assert message.stop_reason == "refusal"
    assert message.content == []


def test_a_bad_directive_says_what_is_wrong(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.BadRequestError) as caught:
        anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=ask(input=-1))
    assert "input" in caught.value.message
    assert "body channel" in caught.value.message


def test_a_retry_succeeds_once_the_fault_is_spent(server_url: str) -> None:
    client = Anthropic(base_url=server_url, api_key="stuntllm-test-key", max_retries=2)
    try:
        message = client.messages.create(
            model=MODEL, max_tokens=64, messages=ask(fault="500", fail_times=1, tag="retry")
        )
    finally:
        client.close()
    assert message.stop_reason == "end_turn"


def test_reset_is_a_connection_error(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.APIConnectionError):
        anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=ask(fault="reset"))


def test_hang_is_a_connection_error_once_the_delay_has_passed(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.APIConnectionError):
        anthropic_client.messages.create(
            model=MODEL, max_tokens=64, messages=ask(fault="hang", delay_ms=200)
        )


def test_a_cut_stream_ends_before_its_last_event(anthropic_client: Anthropic) -> None:
    seen: list[str] = []

    def read() -> None:
        with anthropic_client.messages.stream(
            model=MODEL, max_tokens=64, messages=ask(text="abcdefghijkl", fault="cut")
        ) as stream:
            seen.extend(event.type for event in stream)

    with pytest.raises(anthropic.APIConnectionError):
        read()
    assert "message_stop" not in seen


def test_midstream_raises_the_streams_error(anthropic_client: Anthropic) -> None:
    with (
        pytest.raises(anthropic.AnthropicError),
        anthropic_client.messages.stream(
            model=MODEL, max_tokens=64, messages=ask(text="abcdefghijkl", fault="midstream")
        ) as stream,
    ):
        stream.get_final_message()


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = Anthropic(
        base_url=f"{server_url}/gw/dep-a", api_key="stuntllm-test-key", max_retries=0
    )
    try:
        client.messages.create(model=MODEL, max_tokens=64, messages=ask(tag="labelled"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["status"]) == (
        "gw/dep-a",
        "anthropic_messages",
        200,
    )


def test_a_mid_conversation_system_message(anthropic_client: Anthropic) -> None:
    turns: list[Any] = [*ask(), {"role": "system", "content": "be brief"}]
    message = anthropic_client.messages.create(model=MODEL, max_tokens=64, messages=turns)
    assert message.stop_reason == "end_turn"
    assert anthropic_client.messages.count_tokens(model=MODEL, messages=turns).input_tokens > 0


def test_turn_scoped_and_effort_only_messages(anthropic_client: Anthropic) -> None:
    message = anthropic_client.beta.messages.create(
        model=MODEL,
        max_tokens=64,
        betas=[
            "mid-conversation-system-clear-at-2026-08-21",
            "mid-conversation-output-config-2026-07-01",
        ],
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "system", "content": [], "output_config": {"effort": "low"}},
            {"role": "system", "content": "be brief", "clear_at": "next_user_message"},
        ],
    )
    assert message.stop_reason == "end_turn"


def test_a_misplaced_system_message_is_the_sdks_bad_request(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.BadRequestError, match="cannot be the first message"):
        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}],
        )


EDITS: Any = {
    "edits": [
        {
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens", "value": 1},
            "keep": {"type": "tool_uses", "value": 0},
        }
    ]
}
EDITED_TURNS: list[Any] = [
    {"role": "user", "content": "go"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "x" * 400}],
    },
]
EDITING = ["context-management-2025-06-27"]


def test_context_management_is_answered_whole_and_in_a_stream(
    anthropic_client: Anthropic,
) -> None:
    ask_for: Any = {
        "model": MODEL,
        "max_tokens": 64,
        "betas": EDITING,
        "messages": EDITED_TURNS,
        "context_management": EDITS,
    }
    message = anthropic_client.beta.messages.create(**ask_for)
    with anthropic_client.beta.messages.stream(**ask_for) as stream:
        events = list(stream)
        streamed = stream.get_final_message()
    for answer in (message, streamed):
        assert answer.context_management is not None
        [done] = answer.context_management.applied_edits
        assert done.type == "clear_tool_uses_20250919"
        assert done.cleared_tool_uses == 1
        assert done.cleared_input_tokens > 0
    [delta] = [event for event in events if event.type == "message_delta"]
    assert delta.context_management is not None
    [start] = [event for event in events if event.type == "message_start"]
    assert start.message.context_management is None


def test_count_tokens_reports_the_original_count(anthropic_client: Anthropic) -> None:
    counted = anthropic_client.beta.messages.count_tokens(
        model=MODEL, betas=EDITING, messages=EDITED_TURNS, context_management=EDITS
    )
    assert counted.context_management is not None
    assert counted.context_management.original_input_tokens > counted.input_tokens


def test_an_answer_to_a_request_without_context_management_has_none(
    anthropic_client: Anthropic,
) -> None:
    message = anthropic_client.beta.messages.create(model=MODEL, max_tokens=64, messages=ask())
    assert "context_management" not in message.model_fields_set
