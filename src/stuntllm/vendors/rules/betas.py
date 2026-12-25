"""Fields an Anthropic model reads only when a beta is on, and the refusal when it is not.

Anthropic ships some request fields behind a beta: the field is valid only when the request
names the beta that unlocks it, and a request that sends the field without it is a 400 that
calls the field an extra input, as it would any name the model does not know. A gateway that
injects the beta (and loses it when the client sends betas of its own) meets exactly this.

`GATED` is the table: one row per field. To add a field, add a `GatedField` row; nothing else
changes. Where a request carries its betas depends on the protocol, and `betas_of` is the one
place that says:

- Anthropic Messages: the `anthropic-beta` header, comma-separated, names in any case;
- Bedrock Converse: `additionalModelRequestFields.anthropic_beta`, a list;
- Bedrock InvokeModel: `anthropic_beta` in the body, a list.

The refusal is Anthropic's own wording. Bedrock wraps what the model says in
`The model returned the following errors: ...`, so the two Bedrock protocols prefix it. The
Bedrock wording was observed on a real Converse call (claude-opus-5-5 on an application
inference profile, 2026-12-18): `The model returned the following errors:
thinking.adaptive.block_binding: Extra inputs are not permitted`. The Messages wording is
the same pydantic text without the wrapper, and is the mock's inference where no body is
published for it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

EXTRA = "{path}: Extra inputs are not permitted"
"""pydantic's wording for a field the request does not take."""

BEDROCK_WRAP = "The model returned the following errors: {text}"
"""What Bedrock puts in front of the model's own validation errors."""

BEDROCK_PROTOCOLS = ("bedrock_converse", "bedrock_invoke")
PROTOCOLS = ("anthropic_messages", *BEDROCK_PROTOCOLS)
"""The protocols whose betas the table knows where to read; any other is not checked."""


@dataclass(frozen=True)
class GatedField:
    """A field and the beta that unlocks it.

    `path` is where the field sits in the Messages body. `tagged` says its parent object is a
    union told apart by `type`, which the refusal names in the path: Anthropic reports
    `thinking.adaptive.block_binding`, not `thinking.block_binding`.
    """

    path: tuple[str, ...]
    beta: str
    tagged: bool = False


GATED: tuple[GatedField, ...] = (
    GatedField(("thinking", "block_binding"), "thinking-binding-controls-2026-08-01", tagged=True),
)
"""Every beta-gated field of the request, in the order they are checked."""

SYSTEM_MESSAGE_GATED: tuple[GatedField, ...] = (
    GatedField(("clear_at",), "mid-conversation-system-clear-at-2026-08-21"),
    GatedField(("output_config",), "mid-conversation-output-config-2026-07-01"),
)
"""The beta-gated fields of a `system` message in `messages`, each refused at
`messages.N.<field>` (https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
and .../effort-per-message). Converse does not take such a message at all."""


CONTEXT_BETAS: Mapping[str, str] = {
    "clear_tool_uses_20250919": "context-management-2025-06-27",
    "clear_thinking_20251015": "context-management-2025-06-27",
    "compact_20260112": "compact-2026-01-12",
}
"""The beta each edit of `context_management` needs. The field itself is read under any of
them (https://platform.claude.com/docs/en/build-with-claude/context-editing and
.../compaction-threshold)."""

EDIT_UNKNOWN = "{path}: {type!r} is not a 'type' this API knows ({known})"
"""INFERRED: an edit whose beta is off is not among the request's kinds of edit."""


def betas_of(
    protocol: str, body: Mapping[str, Any], headers: Sequence[tuple[str, str]]
) -> set[str]:
    """The betas a request names, lower-cased, where its protocol carries them."""
    if protocol == "anthropic_messages":
        return {
            name.strip().lower()
            for key, value in headers
            if key.lower() == "anthropic-beta"
            for name in value.split(",")
            if name.strip()
        }
    listed: Any = None
    if protocol == "bedrock_converse":
        fields = body.get("additionalModelRequestFields")
        listed = fields.get("anthropic_beta") if isinstance(fields, Mapping) else None
    elif protocol == "bedrock_invoke":
        listed = body.get("anthropic_beta")
    if not isinstance(listed, list):
        return set()
    return {item.strip().lower() for item in listed if isinstance(item, str)}


def body_of(protocol: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The Messages body the request carries: Converse keeps the model's fields apart."""
    if protocol == "bedrock_converse":
        fields = body.get("additionalModelRequestFields")
        return fields if isinstance(fields, Mapping) else {}
    return body


def gated(protocol: str, body: Mapping[str, Any], headers: Sequence[tuple[str, str]]) -> str | None:
    """The refusal for the first gated field sent without its beta, or None."""
    if protocol not in PROTOCOLS:
        return None
    betas = betas_of(protocol, body, headers)
    text = _context_refusal(body_of(protocol, body), betas)
    if text is not None:
        return _said(protocol, text)
    for row, parent, path in _sent(protocol, body_of(protocol, body)):
        if row.beta.lower() in betas:
            continue
        shown = list(path)
        kind = parent.get("type")
        if row.tagged and isinstance(kind, str):
            shown.insert(len(shown) - 1, kind)
        return _said(protocol, EXTRA.format(path=".".join(shown)))
    return None


def _said(protocol: str, text: str) -> str:
    """A model's refusal as the protocol's vendor words it."""
    return BEDROCK_WRAP.format(text=text) if protocol in BEDROCK_PROTOCOLS else text


def _context_refusal(view: Mapping[str, Any], betas: set[str]) -> str | None:
    """What is wrong with `context_management` under these betas, or None."""
    if "context_management" not in view:
        return None
    if betas.isdisjoint(CONTEXT_BETAS.values()):
        return EXTRA.format(path="context_management")
    field = view["context_management"]
    edits = field.get("edits") if isinstance(field, Mapping) else None
    known = ", ".join(sorted(kind for kind, beta in CONTEXT_BETAS.items() if beta in betas))
    for number, edit in enumerate(edits if isinstance(edits, list) else []):
        kind = edit.get("type") if isinstance(edit, Mapping) else None
        if isinstance(kind, str) and kind in CONTEXT_BETAS and CONTEXT_BETAS[kind] not in betas:
            path = f"context_management.edits.{number}"
            return EDIT_UNKNOWN.format(path=path, type=kind, known=known)
    return None


def _sent(
    protocol: str, view: Mapping[str, Any]
) -> Iterator[tuple[GatedField, Mapping[str, Any], tuple[str, ...]]]:
    """Every gated field the request carries: its row, the object holding it, and its path."""
    for row in GATED:
        parent: Any = view
        for step in row.path[:-1]:
            parent = parent.get(step) if isinstance(parent, Mapping) else None
        if isinstance(parent, Mapping) and row.path[-1] in parent:
            yield row, parent, row.path
    messages = view.get("messages")
    if protocol == "bedrock_converse" or not isinstance(messages, list):
        return
    for number, message in enumerate(messages):
        if isinstance(message, Mapping) and message.get("role") == "system":
            for row in SYSTEM_MESSAGE_GATED:
                if row.path[-1] in message:
                    yield row, message, ("messages", str(number), *row.path)
