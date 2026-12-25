"""Context editing: what a request's `context_management` takes out of the conversation.

https://platform.claude.com/docs/en/build-with-claude/context-editing. The edits apply to the
prompt the model reads, in the order listed; the client keeps the whole history, so every
request is judged from scratch. Tokens are the mock's own count of the prompt
(`core.prompt_cache.tokens_of`), and a `trigger` is measured against it, never against a
directive's `input`.

`clear_tool_uses_20250919` clears the results of the oldest client tool calls (server tools'
blocks are left alone). `clear_thinking_20251015` drops the thinking blocks of all but the
last turns. `compact_20260112` is taken and does nothing: the mock writes no summary.

INFERRED, as the page does not say: `keep` counts the excluded tools' calls too; a cleared
result counts no tokens (the real API leaves a placeholder of unpublished size); a `trigger`
is passed only by a count above its value; thinking cleared by default, without the strategy,
is not emulated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from stuntllm.core.prompt_cache import tokens_of
from stuntllm.protocols.anthropic_compat.prompt import prompt_parts
from stuntllm.specs.context_management import (
    CLEAR_THINKING,
    CLEAR_TOOL_USES,
    CONTEXT_MANAGEMENT,
)

DEFAULT_TRIGGER: Mapping[str, Any] = {"type": "input_tokens", "value": 100_000}
DEFAULT_KEPT_USES = 3
DEFAULT_KEPT_TURNS = 1

THINKING_BLOCKS = ("thinking", "redacted_thinking")


@dataclass(frozen=True)
class Edited:
    """The request after its edits: `applied` is None when it asked for none to be judged."""

    body: Mapping[str, Any]
    applied: tuple[dict[str, Any], ...] | None = None
    cleared_tokens: int = 0


def apply(body: Mapping[str, Any]) -> Edited:
    """The body as the model reads it, and what each edit that changed it reports."""
    field = body.get("context_management")
    messages = body.get("messages")
    # A batch's params reach here unchecked: a field the schema refuses is left unread.
    if field is None or CONTEXT_MANAGEMENT.check(field) or not isinstance(messages, list):
        return Edited(body)
    applied: list[dict[str, Any]] = []
    total = 0
    for edit in field.get("edits", []):
        if edit["type"] == CLEAR_TOOL_USES:
            turns, counted = _clear_tool_uses(body, edit)
            name = "cleared_tool_uses"
        elif edit["type"] == CLEAR_THINKING:
            turns, counted = _clear_thinking(body, edit)
            name = "cleared_thinking_turns"
        else:
            continue
        if not counted:
            continue
        edited = {**body, "messages": turns}
        cleared = _size(body) - _size(edited)
        if cleared < (edit.get("clear_at_least") or {}).get("value", 0):
            continue
        body = edited
        total += cleared
        applied.append({"type": edit["type"], name: counted, "cleared_input_tokens": cleared})
    return Edited(body, tuple(applied), total)


def _size(body: Mapping[str, Any]) -> int:
    return sum(tokens_of(part.text) for part in prompt_parts(body))


def _blocks(message: object) -> Sequence[Any]:
    content = message.get("content") if isinstance(message, Mapping) else None
    return content if isinstance(content, list) else ()


def _clear_tool_uses(body: Mapping[str, Any], edit: Mapping[str, Any]) -> tuple[list[Any], int]:
    """The messages with the old calls cleared, and how many were."""
    messages: list[Any] = body["messages"]
    pairs = _tool_pairs(messages)
    trigger = edit.get("trigger", DEFAULT_TRIGGER)
    measured = len(pairs) if trigger["type"] == "tool_uses" else _size(body)
    if measured <= trigger["value"]:
        return messages, 0
    keep = edit["keep"]["value"] if "keep" in edit else DEFAULT_KEPT_USES
    excluded = edit.get("exclude_tools") or []
    inputs = edit.get("clear_tool_inputs")
    changed: dict[tuple[int, int], dict[str, Any]] = {}
    cleared = 0
    for name, use_at, result_at in pairs[: max(0, len(pairs) - keep)]:
        if name in excluded:
            continue
        result = messages[result_at[0]]["content"][result_at[1]]
        changed[result_at] = {key: value for key, value in result.items() if key != "content"}
        if inputs is True or (isinstance(inputs, list) and name in inputs):
            changed[use_at] = {**messages[use_at[0]]["content"][use_at[1]], "input": {}}
        cleared += 1
    return _replaced(messages, changed), cleared


def _tool_pairs(messages: Sequence[Any]) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    """Every client tool call that was answered, oldest first: its tool's name, and where the
    call and the result are. A call answered `status: "running"` is never cleared or counted."""
    uses: list[tuple[str, str, tuple[int, int]]] = []
    results: dict[str, tuple[int, int]] = {}
    running: set[str] = set()
    for number, message in enumerate(messages):
        for index, block in enumerate(_blocks(message)):
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "tool_use":
                uses.append((str(block.get("id")), str(block.get("name")), (number, index)))
            elif block.get("type") == "tool_result":
                asked = str(block.get("tool_use_id"))
                results[asked] = (number, index)
                if block.get("status") == "running":
                    running.add(asked)
    return [
        (name, at, results[use_id])
        for use_id, name, at in uses
        if use_id in results and use_id not in running
    ]


def _clear_thinking(body: Mapping[str, Any], edit: Mapping[str, Any]) -> tuple[list[Any], int]:
    """The messages without the old turns' thinking, and how many turns lost some.

    A user message of `tool_result` blocks alone continues the turn in progress, any other
    starts a new one; the turn in progress is one of those kept."""
    messages: list[Any] = body["messages"]
    keep = edit.get("keep", {"type": "thinking_turns", "value": DEFAULT_KEPT_TURNS})
    if keep == "all" or keep["type"] == "all":
        return messages, 0
    turns: list[int] = []
    turn = 0
    for message in messages:
        if _asks(message):
            turn += 1
        turns.append(turn)
    result = list(messages)
    lost: set[int] = set()
    for number, message in enumerate(messages):
        if turns[number] > turn - keep["value"]:
            continue
        blocks = _blocks(message)
        left = [
            block
            for block in blocks
            if not (isinstance(block, Mapping) and block.get("type") in THINKING_BLOCKS)
        ]
        if len(left) < len(blocks):
            result[number] = {**message, "content": left}
            lost.add(turns[number])
    return result, len(lost)


def _asks(message: object) -> bool:
    """Whether a message is a user's new ask."""
    if not isinstance(message, Mapping) or message.get("role") != "user":
        return False
    if isinstance(message.get("content"), str):
        return True
    return any(
        not isinstance(block, Mapping) or block.get("type") != "tool_result"
        for block in _blocks(message)
    )


def _replaced(
    messages: Sequence[Any], changed: Mapping[tuple[int, int], dict[str, Any]]
) -> list[Any]:
    """The messages with the blocks at those places swapped, the rest as they were."""
    result = list(messages)
    for (number, index), block in changed.items():
        content = list(result[number]["content"])
        content[index] = block
        result[number] = {**result[number], "content": content}
    return result
