"""What the clearing edits take out of a conversation, and what they say they took."""

from __future__ import annotations

from typing import Any

from stuntllm.protocols.anthropic_compat.context_editing import apply

LOW = {"type": "input_tokens", "value": 1}
NONE_KEPT = {"type": "tool_uses", "value": 0}


def tools(**options: Any) -> dict[str, Any]:
    return {"type": "clear_tool_uses_20250919", "trigger": LOW, **options}


def thinking(**options: Any) -> dict[str, Any]:
    return {"type": "clear_thinking_20251015", **options}


def round_trip(number: int, name: str = "read", **result: Any) -> list[dict[str, Any]]:
    call = {"type": "tool_use", "id": f"toolu_{number}", "name": name, "input": {"path": "a" * 40}}
    answer = {
        "type": "tool_result",
        "tool_use_id": f"toolu_{number}",
        "content": "x" * 400,
        **result,
    }
    return [{"role": "assistant", "content": [call]}, {"role": "user", "content": [answer]}]


def thought(text: str) -> list[dict[str, Any]]:
    block = {"type": "thinking", "thinking": text * 100, "signature": "s"}
    return [{"role": "assistant", "content": [block, {"type": "text", "text": "done"}]}]


ASK = {"role": "user", "content": "go"}
THREE = [ASK, *round_trip(1), *round_trip(2, "search"), *round_trip(3)]


def run(messages: list[dict[str, Any]], *edits: dict[str, Any]) -> Any:
    return apply({"messages": messages, "context_management": {"edits": list(edits)}})


def results(edited: Any) -> list[bool]:
    """Whether each tool result of the edited conversation still has its content."""
    return [
        "content" in block
        for message in edited.body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "tool_result"
    ]


def inputs(edited: Any) -> list[bool]:
    return [
        bool(block["input"])
        for message in edited.body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "tool_use"
    ]


def test_without_the_field_nothing_is_read() -> None:
    body = {"messages": THREE}
    edited = apply(body)
    assert edited.applied is None
    assert edited.cleared_tokens == 0
    assert edited.body is body


def test_the_oldest_results_are_cleared_and_keep_stays() -> None:
    edited = run(THREE, tools(keep={"type": "tool_uses", "value": 1}))
    assert results(edited) == [False, False, True]
    assert inputs(edited) == [True, True, True]
    [done] = edited.applied
    assert done["type"] == "clear_tool_uses_20250919"
    assert done["cleared_tool_uses"] == 2
    assert done["cleared_input_tokens"] == edited.cleared_tokens > 150
    assert THREE[2]["content"][0]["content"] == "x" * 400, "the request itself is not changed"


def test_three_uses_are_kept_by_default() -> None:
    assert run(THREE, tools()).applied == ()
    assert run([*THREE, *round_trip(4)], tools()).applied[0]["cleared_tool_uses"] == 1


def test_the_default_trigger_is_100000_input_tokens() -> None:
    long = [*THREE, *round_trip(4, content="x" * 400_000)]
    edit = {"type": "clear_tool_uses_20250919"}
    assert run([*THREE, *round_trip(4)], edit).applied == ()
    assert run(long, edit).applied[0]["cleared_tool_uses"] == 1


def test_a_tool_use_trigger_counts_uses_and_fires_past_its_value() -> None:
    keep = {"type": "tool_uses", "value": 1}
    assert run(THREE, tools(trigger={"type": "tool_uses", "value": 3}, keep=keep)).applied == ()
    assert run(THREE, tools(trigger={"type": "tool_uses", "value": 2}, keep=keep)).applied


def test_clear_at_least_applies_the_edit_whole_or_not_at_all() -> None:
    edit = tools(keep=NONE_KEPT, clear_at_least={"type": "input_tokens", "value": 100_000})
    edited = run(THREE, edit)
    assert edited.applied == ()
    assert results(edited) == [True, True, True]


def test_an_excluded_tool_is_never_cleared() -> None:
    edited = run(THREE, tools(keep=NONE_KEPT, exclude_tools=["search"]))
    assert results(edited) == [False, True, False]


def test_clear_tool_inputs_takes_the_arguments_too() -> None:
    assert inputs(run(THREE, tools(keep=NONE_KEPT, clear_tool_inputs=True))) == [False] * 3
    named = run(THREE, tools(keep=NONE_KEPT, clear_tool_inputs=["search"]))
    assert inputs(named) == [True, False, True]


def test_a_running_call_and_a_call_with_no_result_are_left_alone() -> None:
    turns = [ASK, *round_trip(1, status="running"), *round_trip(2)[:1]]
    assert run(turns, tools(keep=NONE_KEPT)).applied == ()


TURNS = [ASK, *thought("a"), ASK, *thought("b"), ASK, *thought("c"), ASK]


def thoughts(edited: Any) -> list[str]:
    return [
        block["thinking"][0]
        for message in edited.body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "thinking"
    ]


def test_one_turn_is_kept_by_default_and_a_new_ask_is_a_turn() -> None:
    edited = run(TURNS, thinking())
    assert thoughts(edited) == []
    assert edited.applied[0]["type"] == "clear_thinking_20251015"
    assert edited.applied[0]["cleared_thinking_turns"] == 3
    assert edited.applied[0]["cleared_input_tokens"] == edited.cleared_tokens > 0


def test_keep_counts_the_turn_in_progress() -> None:
    edited = run(TURNS, thinking(keep={"type": "thinking_turns", "value": 2}))
    assert thoughts(edited) == ["c"]
    assert edited.applied[0]["cleared_thinking_turns"] == 2


def test_a_message_of_tool_results_continues_the_turn() -> None:
    turns = [ASK, *thought("a"), *round_trip(1)]
    assert thoughts(run(turns, thinking())) == ["a"]


def test_keeping_all_clears_nothing() -> None:
    for keep in ("all", {"type": "all"}):
        assert run(TURNS, thinking(keep=keep)).applied == ()


def test_both_strategies_report_in_the_order_listed() -> None:
    turns = [ASK, *thought("a"), *round_trip(1), ASK]
    edited = run(turns, thinking(), tools(keep=NONE_KEPT))
    assert [done["type"] for done in edited.applied] == [
        "clear_thinking_20251015",
        "clear_tool_uses_20250919",
    ]
    assert edited.cleared_tokens == sum(done["cleared_input_tokens"] for done in edited.applied)


def test_compaction_is_taken_and_does_nothing() -> None:
    edited = run(THREE, {"type": "compact_20260112"})
    assert edited.applied == ()
    assert edited.cleared_tokens == 0
