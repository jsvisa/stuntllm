"""Mid-conversation `system` messages: what one may carry and where it may stand.

https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages ("Turn-
scoped system messages" and "Limitations") and
https://platform.claude.com/docs/en/build-with-claude/effort-per-message. These are rules about
the order of turns and about fields that depend on each other, which the schema tree cannot say.
They hold for every model; which models take a system message at all is the model's flag
(`vendors.rules`).

Published wording: the refusals of `clear_at` and of a turn-scoped message's fields, from the
page above. INFERRED, the mock's own wording, as no body is published for it: every placement
refusal, a message with neither content nor effort, and a bad `output_config`.

`content` is optional on a system message alone
(https://platform.claude.com/docs/en/api/beta/messages/create, `BetaSystemMessageParam`).

A stateless server cannot know what a client sent before, so "an effort-only message goes after
everything already sent" is not checked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from stuntllm.specs import Node, mapping, nullable, string

CLEAR_AT_VALUES = ("next_user_message", "never")
TURN_SCOPED = "next_user_message"
"""The `clear_at` under which a message renders only until a later user message."""

CLEAR_AT_ROLE = "messages.{at}.clear_at: clear_at is only permitted on role 'system' messages"
CLEAR_AT_VALUE = "messages.{at}.clear_at: Input should be 'next_user_message' or 'never'"
SCOPED_SUFFIX = " (clear_at: 'next_user_message')"
SCOPED_BLOCKS = "messages.{at}: a turn-scoped system message supports text blocks only"
SCOPED_OUTPUT_CONFIG = (
    "messages.{at}: output_config is not permitted on a turn-scoped system message"
)
SCOPED_CACHE_CONTROL = (
    "messages.{at}.content.{block}: cache_control is not permitted on a turn-scoped system message"
)
EXTRA = "messages.{at}.output_config: Extra inputs are not permitted"

NO_CONTENT = "messages.{at}.content: Field required"
EMPTY = "messages.{at}: a system message needs content or output_config.effort"
FIRST = (
    "messages.{at}: a system message with content cannot be the first message; "
    "use the top-level `system` field"
)
BETWEEN = (
    "messages.{at}: a system message cannot come between a `tool_use` block and its `tool_result`"
)
FOLLOW = (
    "messages.{at}: a system message with content must directly follow a user turn or an "
    "assistant turn ending in a server tool result"
)
PRECEDE = (
    "messages.{at}: a system message with content must precede an assistant turn or end "
    "the messages"
)
PAUSED = "messages.{at}: tool changes cannot directly follow a paused turn"

SERVER_TOOL_RESULTS = (
    "advisor_tool_result",
    "bash_code_execution_tool_result",
    "code_execution_tool_result",
    "mcp_tool_result",
    "text_editor_code_execution_tool_result",
    "tool_search_tool_result",
    "web_fetch_tool_result",
    "web_search_tool_result",
)
"""What a turn the server paused, or a server tool finished, ends in."""

TOOL_CHANGES = ("tool_addition", "tool_removal")

OUTPUT_CONFIG: Node = nullable(
    mapping(
        {"effort": nullable(string(enum=("low", "medium", "high", "xhigh", "max")))},
        unknown="{where}: Extra inputs are not permitted",
    )
).styled(True)
"""A system message's `output_config`: the effort alone, `format` stays at the top."""


def renders_nothing(messages: Sequence[object], number: int) -> bool:
    """Whether the system message at `number` puts nothing in front of the model: it is empty,
    or it was scoped to a turn that a later user message ended."""
    message = messages[number]
    if not isinstance(message, Mapping) or message.get("role") != "system":
        return False
    if not message.get("content"):
        return True
    return message.get("clear_at") == TURN_SCOPED and any(
        _role(later) == "user" for later in messages[number + 1 :]
    )


def problems(body: object) -> list[str]:
    """Every way the body's system messages fail, for a body the schema already takes."""
    messages = body.get("messages") if isinstance(body, Mapping) else None
    if not isinstance(messages, list):
        return []
    found = [problem for at, message in enumerate(messages) for problem in _fields(at, message)]
    return found or _placement(messages)


def _fields(at: int, message: Mapping[str, Any]) -> list[str]:
    if message["role"] != "system":
        if "content" not in message:
            return [NO_CONTENT.format(at=at)]
        if "clear_at" in message:
            return [CLEAR_AT_ROLE.format(at=at)]
        return [EXTRA.format(at=at)] if "output_config" in message else []
    if message.get("clear_at") not in (None, *CLEAR_AT_VALUES):
        return [CLEAR_AT_VALUE.format(at=at)]
    config = message.get("output_config")
    if found := OUTPUT_CONFIG.at(f"messages.{at}.output_config").check(config):
        return found
    if message.get("clear_at") == TURN_SCOPED and (found := _scoped(at, message)):
        return found
    if not message.get("content") and not (config and config.get("effort")):
        return [EMPTY.format(at=at)]
    return []


def _scoped(at: int, message: Mapping[str, Any]) -> list[str]:
    """A turn-scoped message is text, with no `output_config` and no breakpoint."""
    blocks = _blocks(message)
    if any(block.get("type") != "text" for block in blocks):
        return [SCOPED_BLOCKS.format(at=at) + SCOPED_SUFFIX]
    if message.get("output_config") is not None:
        return [SCOPED_OUTPUT_CONFIG.format(at=at) + SCOPED_SUFFIX]
    return [
        SCOPED_CACHE_CONTROL.format(at=at, block=index) + SCOPED_SUFFIX
        for index, block in enumerate(blocks)
        if block.get("cache_control") is not None
    ]


def _placement(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Consecutive system messages are judged as one group: if any of them carries content, the
    whole group has to stand where content may. A group that only sets the effort stands
    anywhere."""
    start = 0
    while start < len(messages):
        end = start
        while end < len(messages) and messages[end]["role"] == "system":
            end += 1
        group = messages[start:end]
        carries = any(message.get("content") for message in group)
        if carries and (refusal := _misplaced(messages, start, end)):
            return [refusal.format(at=start)]
        start = end + 1
    return []


def _misplaced(messages: Sequence[Mapping[str, Any]], start: int, end: int) -> str | None:
    """What is wrong with where the group `messages[start:end]` stands, or None."""
    if start == 0:
        return FIRST
    before = messages[start - 1]
    paused = False
    if before["role"] == "assistant":
        blocks = _blocks(before)
        paused = bool(blocks) and blocks[-1].get("type") in SERVER_TOOL_RESULTS
        if not paused:
            asks = any(block.get("type") == "tool_use" for block in blocks)
            return BETWEEN if asks else FOLLOW
    if end < len(messages) and messages[end]["role"] != "assistant":
        return PRECEDE
    if paused and any(
        block.get("type") in TOOL_CHANGES
        for message in messages[start:end]
        for block in _blocks(message)
    ):
        return PAUSED
    return None


def _blocks(message: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, Mapping)]


def _role(message: object) -> object:
    return message.get("role") if isinstance(message, Mapping) else None
