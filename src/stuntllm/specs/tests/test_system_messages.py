"""Mid-conversation `system` messages: what Anthropic takes and where.

https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
"""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.anthropic_messages import (
    validate,
    validate_count,
    validate_invoke,
    validate_vertex,
)

USER = {"role": "user", "content": "hi"}
SAID = {"role": "assistant", "content": "ok"}
CALL = {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}]}
RESULT = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t"}]}
PAUSED = {
    "role": "assistant",
    "content": [
        {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
        {"type": "web_search_tool_result", "tool_use_id": "s", "content": []},
    ],
}
NOTE = {"role": "system", "content": "be brief"}
EFFORT = {"role": "system", "content": [], "output_config": {"effort": "low"}}
BARE_EFFORT = {"role": "system", "output_config": {"effort": "low"}}
"""`content` is optional on a system message:
https://platform.claude.com/docs/en/api/beta/messages/create (`BetaSystemMessageParam`)."""
ADD_TOOL = {
    "role": "system",
    "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "name": "f"}}],
}
SCOPED = {"role": "system", "clear_at": "next_user_message", "content": "one turn only"}


def problems(*turns: dict[str, Any]) -> list[str]:
    return validate({"model": "m", "max_tokens": 16, "messages": list(turns)})


@pytest.mark.parametrize(
    "turns",
    [
        (USER, NOTE),
        (USER, NOTE, SAID, USER),
        (USER, CALL, RESULT, NOTE),
        (USER, PAUSED, NOTE),
        (USER, NOTE, NOTE),
        (USER, EFFORT, NOTE),
        (EFFORT, USER),
        (USER, SAID, EFFORT),
        (USER, SAID, EFFORT, USER),
        (USER, CALL, EFFORT, RESULT),
        (USER, {**NOTE, "clear_at": "never"}),
        (USER, {**NOTE, "clear_at": None}),
        (USER, SCOPED),
        (USER, SCOPED, SAID, USER),
        (USER, {**NOTE, "output_config": {}}),
        (USER, ADD_TOOL),
        (USER, SAID, BARE_EFFORT, USER),
        (BARE_EFFORT, USER),
    ],
)
def test_taken(turns: tuple[dict[str, Any], ...]) -> None:
    assert problems(*turns) == []


FIRST = "cannot be the first message"
FOLLOW = "must directly follow a user turn"
PRECEDE = "must precede an assistant turn"
BETWEEN = "between a `tool_use` block and its `tool_result`"


@pytest.mark.parametrize(
    ("turns", "found"),
    [
        ((NOTE, USER), FIRST),
        ((EFFORT, NOTE, SAID), FIRST),
        ((USER, SAID, NOTE), FOLLOW),
        ((USER, SAID, EFFORT, NOTE), FOLLOW),
        ((USER, NOTE, USER), PRECEDE),
        ((USER, NOTE, EFFORT, USER), PRECEDE),
        ((USER, SCOPED, USER), PRECEDE),
        ((USER, CALL, NOTE, RESULT), BETWEEN),
        ((USER, PAUSED, ADD_TOOL), "cannot directly follow a paused turn"),
        ((USER, {"role": "system", "content": ""}), "needs content or output_config"),
        ((USER, {"role": "system"}), "needs content or output_config"),
        (
            (USER, {"role": "system", "content": [], "output_config": {}}),
            "needs content or output_config",
        ),
    ],
)
def test_placement(turns: tuple[dict[str, Any], ...], found: str) -> None:
    (problem,) = problems(*turns)
    assert found in problem


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_the_other_roles_need_content(role: str) -> None:
    assert problems(USER, {"role": role}) == ["messages.1.content: Field required"]


@pytest.mark.parametrize(
    ("turn", "text"),
    [
        (
            {**USER, "clear_at": "never"},
            "messages.0.clear_at: clear_at is only permitted on role 'system' messages",
        ),
        (
            {**USER, "output_config": {"effort": "low"}},
            "messages.0.output_config: Extra inputs are not permitted",
        ),
    ],
)
def test_fields_of_a_system_message_only(turn: dict[str, Any], text: str) -> None:
    assert problems(turn) == [text]


@pytest.mark.parametrize(
    ("turn", "text"),
    [
        (
            {**NOTE, "clear_at": "soon"},
            "messages.1.clear_at: Input should be 'next_user_message' or 'never'",
        ),
        (
            {**SCOPED, "content": ADD_TOOL["content"]},
            (
                "messages.1: a turn-scoped system message supports text blocks only "
                "(clear_at: 'next_user_message')"
            ),
        ),
        (
            {**SCOPED, "output_config": {"effort": "low"}},
            (
                "messages.1: output_config is not permitted on a turn-scoped system message "
                "(clear_at: 'next_user_message')"
            ),
        ),
        (
            {
                **SCOPED,
                "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}],
            },
            (
                "messages.1.content.0: cache_control is not permitted on a turn-scoped system "
                "message (clear_at: 'next_user_message')"
            ),
        ),
        (
            {**EFFORT, "output_config": {"format": {"type": "json_schema", "schema": {}}}},
            "messages.1.output_config.format: Extra inputs are not permitted",
        ),
    ],
)
def test_what_a_system_message_may_carry(turn: dict[str, Any], text: str) -> None:
    assert problems(USER, turn) == [text]


def test_an_effort_outside_the_ladder() -> None:
    (problem,) = problems(USER, {**EFFORT, "output_config": {"effort": "huge"}})
    assert problem.startswith("messages.1.output_config.effort: ")


def test_every_messages_surface_holds_the_same_rules() -> None:
    good: dict[str, Any] = {"messages": [USER, NOTE]}
    bad: dict[str, Any] = {"messages": [NOTE, USER]}
    surfaces = (
        (validate_count, {"model": "m"}),
        (validate_invoke, {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 16}),
        (validate_vertex, {"anthropic_version": "vertex-2023-10-16", "max_tokens": 16}),
    )
    for check, around in surfaces:
        assert check({**around, **good}) == []
        (problem,) = check({**around, **bad})
        assert FIRST in problem
