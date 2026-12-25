"""`context_management`: the shapes of the three edits and the rules between them."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.anthropic_messages import (
    validate,
    validate_count,
    validate_invoke,
    validate_vertex,
)

HELLO: dict[str, Any] = {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
CLEAR_TOOLS = {"type": "clear_tool_uses_20250919"}
CLEAR_THINKING = {"type": "clear_thinking_20251015"}
COMPACT = {"type": "compact_20260112"}


def problems(*edits: dict[str, Any]) -> list[str]:
    return validate({**HELLO, "model": "m", "context_management": {"edits": list(edits)}})


@pytest.mark.parametrize(
    "edits",
    [
        [],
        [CLEAR_TOOLS],
        [
            {
                **CLEAR_TOOLS,
                "trigger": {"type": "tool_uses", "value": 1},
                "keep": {"type": "tool_uses", "value": 0},
                "clear_at_least": {"type": "input_tokens", "value": 5},
                "exclude_tools": ["memory"],
                "clear_tool_inputs": ["read"],
            }
        ],
        [{**CLEAR_TOOLS, "trigger": {"type": "input_tokens", "value": 1}}],
        [CLEAR_THINKING],
        [{**CLEAR_THINKING, "keep": "all"}],
        [{**CLEAR_THINKING, "keep": {"type": "all"}}],
        [{**CLEAR_THINKING, "keep": {"type": "thinking_turns", "value": 2}}, CLEAR_TOOLS],
        [
            {
                **COMPACT,
                "trigger": {"type": "input_tokens", "value": 50000},
                "pause_after_compaction": True,
                "instructions": "keep the names",
            }
        ],
    ],
)
def test_the_documented_options_are_taken(edits: list[dict[str, Any]]) -> None:
    assert problems(*edits) == []


@pytest.mark.parametrize(
    ("edit", "place"),
    [
        ({"type": "clear_everything"}, "context_management.edits.0"),
        ({**CLEAR_TOOLS, "nonsense": 1}, "context_management.edits.0.nonsense"),
        ({**CLEAR_TOOLS, "trigger": {"type": "seconds", "value": 1}}, "edits.0.trigger"),
        ({**CLEAR_TOOLS, "keep": {"type": "input_tokens", "value": 1}}, "edits.0.keep.type"),
        ({**CLEAR_TOOLS, "keep": {"type": "tool_uses"}}, "edits.0.keep.value"),
        ({**CLEAR_THINKING, "trigger": {"type": "input_tokens", "value": 1}}, "edits.0.trigger"),
        ({**CLEAR_THINKING, "keep": {"type": "thinking_turns", "value": 0}}, "edits.0.keep"),
        ({**CLEAR_THINKING, "keep": {"type": "thinking_turns"}}, "edits.0.keep"),
        ({**COMPACT, "trigger": {"type": "input_tokens", "value": 49999}}, "edits.0.trigger"),
    ],
)
def test_what_the_reference_does_not_give_is_refused(edit: dict[str, Any], place: str) -> None:
    [problem] = problems(edit)
    assert place in problem


def test_thinking_clearing_is_listed_first() -> None:
    [problem] = problems(CLEAR_TOOLS, CLEAR_THINKING)
    assert "clear_thinking_20251015" in problem
    assert "first" in problem


def test_an_unknown_field_of_context_management() -> None:
    assert validate({**HELLO, "model": "m", "context_management": {"edit": []}}) == [
        "context_management.edit: Extra inputs are not permitted"
    ]


def test_every_messages_form_holds_it_to_the_same_shape() -> None:
    bad = {"context_management": {"edits": [{"type": "nope"}]}}
    messages = HELLO["messages"]
    assert validate_count({"model": "m", "messages": messages, **bad})
    assert validate_invoke({**HELLO, "anthropic_version": "bedrock-2023-05-31", **bad})
    assert validate_vertex({**HELLO, "anthropic_version": "vertex-2023-10-16", **bad})
