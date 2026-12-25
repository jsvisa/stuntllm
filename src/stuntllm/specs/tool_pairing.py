"""Tool calls and their results: each result answers a call, and each call is answered.

A rule about the order of turns, which the schema tree cannot say. One function per body
shape: `problems` (Messages, InvokeModel, Vertex AI), `converse_problems` (Bedrock Converse),
both always on, and `chat_problems` (OpenAI's Chat Completions), which only OpenAI's own
models are held to (`vendors.rules`). Only the client's tools are paired: what a server tool
or an MCP connector did is the provider's own.

Every one of them leaves a call that ends the list unanswered on the Messages shapes: no page
says the vendors refuse it.

Messages (https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls and
.../make-tool-calls-async): the results open the next `user` turn, consecutive messages of one
role are one turn, and `system` messages are passed over (their placement is
`system_messages`'). A call whose result said `status: "running"` may be answered again later.

Wording. Published: the missing-result text (.../tool-use/server-tools) and, from 400 bodies
quoted in public issue trackers, the unexpected-result and two-results texts, both Converse
texts and the three Chat Completions texts. INFERRED: which problem is named when a request
has several, and that the missing-result text's `messages.N` is the calling message (one
published report shows it).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

MISSING = (
    "messages.{at}: `tool_use` ids were found without `tool_result` blocks immediately after: "
    "{ids}. Each `tool_use` block must have a corresponding `tool_result` block in the next "
    "message."
)
UNEXPECTED = (
    "messages.{at}.content.{block}: unexpected `tool_use_id` found in `tool_result` blocks: "
    "{id}. Each `tool_result` block must have a corresponding `tool_use` block in the previous "
    "message."
)
TWICE = (
    "messages.{at}.content.{block}: each tool_use must have a single result. Found multiple "
    "`tool_result` blocks with id: {id}"
)

CONVERSE_MISSING = (
    "Expected toolResult blocks at messages.{at}.content for the following Ids: {ids}"
)
CONVERSE_FOUND = ", but found: {ids}"
CONVERSE_EXCESS = (
    "The number of toolResult blocks at messages.{at}.content exceeds the number of toolUse "
    "blocks of previous turn."
)

CHAT_MISSING = (
    "An assistant message with 'tool_calls' must be followed by tool messages responding to "
    "each 'tool_call_id'. The following tool_call_ids did not have response messages: {ids}"
)
CHAT_ORPHAN = (
    "Invalid parameter: messages with role 'tool' must be a response to a preceeding message "
    "with 'tool_calls'."
)
"""The vendor's own spelling."""
CHAT_OTHER = (
    "Invalid parameter: 'tool_call_id' of '{id}' not found in 'tool_calls' of previous message."
)

Placed = tuple[int, int, Mapping[str, Any]]
"""A content block: its message's place, its own place in that message, and itself."""


def problems(body: object) -> list[str]:
    """The first unpaired call or result of a Messages body the schema already takes."""
    if not isinstance(body, Mapping) or "thread" in body:
        # A thread holds the earlier turns itself: the calls are not in the request.
        return []
    asked: dict[str, int] = {}
    running: set[str] = set()
    for role, blocks in _turns(body.get("messages")):
        if role == "assistant":
            asked = {block["id"]: at for at, _, block in blocks if block.get("type") == "tool_use"}
            continue
        answered: set[str] = set()
        leading = True
        seen: set[str] = set()
        for at, index, block in blocks:
            if block.get("type") != "tool_result":
                leading = False
                continue
            identifier = block["tool_use_id"]
            if identifier in seen:
                return [TWICE.format(at=at, block=index, id=identifier)]
            seen.add(identifier)
            if identifier not in asked and identifier not in running:
                return [UNEXPECTED.format(at=at, block=index, id=identifier)]
            # A result after other content does not answer: the results open the turn.
            if leading:
                answered.add(identifier)
            if block.get("status") == "running":
                running.add(identifier)
        missing = [identifier for identifier in asked if identifier not in answered]
        if missing:
            return [MISSING.format(at=asked[missing[0]], ids=", ".join(missing))]
        asked = {}
    return []


def converse_problems(body: object) -> list[str]:
    """The first unpaired `toolUse` or `toolResult` of a Converse body."""
    if not isinstance(body, Mapping):
        return []
    asked: list[str] = []
    for role, blocks in _turns(body.get("messages")):
        if role == "assistant":
            asked = [
                use["toolUseId"]
                for _, _, block in blocks
                if (use := block.get("toolUse")) and use.get("type") != "server_tool_use"
            ]
            continue
        results = [(at, block["toolResult"]) for at, _, block in blocks if "toolResult" in block]
        found = [result["toolUseId"] for _, result in results]
        at = results[0][0] if results else blocks[0][0] if blocks else 0
        if len(found) > len(asked):
            return [CONVERSE_EXCESS.format(at=at)]
        missing = [identifier for identifier in asked if identifier not in found]
        if missing:
            text = CONVERSE_MISSING.format(at=at, ids=", ".join(missing))
            others = [identifier for identifier in found if identifier not in asked]
            return [text + CONVERSE_FOUND.format(ids=", ".join(others)) if others else text]
        asked = []
    return []


def chat_problems(body: object) -> str | None:
    """What OpenAI refuses in the `tool` messages of a Chat Completions body, or None.

    `system` and `developer` messages between a call and its answer are passed over: no
    refusal of one is published. The legacy `function_call` is not paired.
    """
    messages = body.get("messages") if isinstance(body, Mapping) else None
    if not isinstance(messages, list):
        return None
    calls: list[str] | None = None
    waiting: list[str] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = message.get("role")
        if role in ("system", "developer", "function"):
            continue
        if role == "tool":
            identifier = str(message.get("tool_call_id"))
            if calls is None:
                return CHAT_ORPHAN
            if identifier not in calls:
                return CHAT_OTHER.format(id=identifier)
            waiting = [call for call in waiting if call != identifier]
            continue
        if waiting:
            break
        made = message.get("tool_calls") if role == "assistant" else None
        calls = [str(call.get("id")) for call in made] if made else None
        waiting = list(calls or [])
    return CHAT_MISSING.format(ids=", ".join(waiting)) if waiting else None


def _turns(messages: object) -> list[tuple[str, Sequence[Placed]]]:
    """The conversation's turns: consecutive messages of a role are one, `system` messages
    are left out, and a string content is one text block."""
    turns: list[tuple[str, list[Placed]]] = []
    for at, message in enumerate(messages if isinstance(messages, list) else []):
        role = message.get("role") if isinstance(message, Mapping) else None
        if role not in ("user", "assistant"):
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        if not turns or turns[-1][0] != role:
            turns.append((role, []))
        turns[-1][1].extend(
            (at, index, block) for index, block in enumerate(blocks) if isinstance(block, Mapping)
        )
    return list(turns)
