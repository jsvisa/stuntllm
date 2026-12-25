"""`context_management`: the edits of context editing and of threshold compaction.

https://platform.claude.com/docs/en/build-with-claude/context-editing and
https://platform.claude.com/docs/en/build-with-claude/compaction-threshold. `clear_tool_inputs`
also takes a list of tool names, as the SDK's `BetaClearToolUses20250919EditParam` types it.

INFERRED, the mock's own wording, as no body is published for it: every refusal here, the
rule that thinking clearing comes first and compaction's lowest trigger included, which the
pages state as rules.
"""

from __future__ import annotations

from collections.abc import Mapping

from stuntllm.specs import (
    Node,
    array,
    boolean,
    discriminated,
    integer,
    mapping,
    nullable,
    string,
)

CLEAR_TOOL_USES = "clear_tool_uses_20250919"
CLEAR_THINKING = "clear_thinking_20251015"
COMPACT = "compact_20260112"

COMPACT_MINIMUM_TRIGGER = 50_000

UNKNOWN = "{where}: Extra inputs are not permitted"
MISSING = "{where}: Field required"
THINKING_FIRST = (
    "context_management.edits.{at}: `clear_thinking_20251015` must be the first edit in `edits`"
)


def _record(fields: dict[str, Node], *, required: tuple[str, ...] = ("type",)) -> Node:
    return mapping(fields, required=required, unknown=UNKNOWN, missing=MISSING)


def _measure(kind: str, *, minimum: int = 0) -> Node:
    """A `{type, value}` pair of one type."""
    return _record(
        {"type": string(enum=(kind,)), "value": integer(minimum=minimum)},
        required=("type", "value"),
    )


TRIGGER = discriminated("type", {kind: _measure(kind) for kind in ("input_tokens", "tool_uses")})

THINKING_KEEP = Node(
    either=(
        discriminated(
            "type",
            {
                "thinking_turns": _measure("thinking_turns", minimum=1),
                "all": _record({"type": string(enum=("all",))}),
            },
        ),
        string(enum=("all",)),
    )
)

EDIT = discriminated(
    "type",
    {
        CLEAR_TOOL_USES: _record(
            {
                "type": string(),
                "trigger": TRIGGER,
                "keep": _measure("tool_uses"),
                "clear_at_least": nullable(_measure("input_tokens")),
                "exclude_tools": nullable(array(string())),
                "clear_tool_inputs": nullable(boolean(), array(string())),
            }
        ),
        CLEAR_THINKING: _record({"type": string(), "keep": THINKING_KEEP}),
        COMPACT: _record(
            {
                "type": string(),
                "trigger": nullable(_measure("input_tokens", minimum=COMPACT_MINIMUM_TRIGGER)),
                "pause_after_compaction": boolean(),
                "instructions": nullable(string()),
            }
        ),
    },
)

CONTEXT_MANAGEMENT = nullable(_record({"edits": array(EDIT)}, required=()))


def problems(body: object) -> list[str]:
    """The rules between edits, for a body the schema already takes."""
    field = body.get("context_management") if isinstance(body, Mapping) else None
    edits = field.get("edits", []) if isinstance(field, Mapping) else []
    return [
        THINKING_FIRST.format(at=at)
        for at, edit in enumerate(edits)
        if at and edit["type"] == CLEAR_THINKING
    ]
