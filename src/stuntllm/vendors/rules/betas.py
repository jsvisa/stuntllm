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

from collections.abc import Mapping, Sequence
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
"""Every beta-gated field, in the order they are checked."""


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


def _body_of(protocol: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The Messages body the request carries: Converse keeps the model's fields apart."""
    if protocol == "bedrock_converse":
        fields = body.get("additionalModelRequestFields")
        return fields if isinstance(fields, Mapping) else {}
    return body


def gated(protocol: str, body: Mapping[str, Any], headers: Sequence[tuple[str, str]]) -> str | None:
    """The refusal for the first gated field sent without its beta, or None."""
    if protocol not in PROTOCOLS:
        return None
    view = _body_of(protocol, body)
    betas = None
    for row in GATED:
        parent: Any = view
        for step in row.path[:-1]:
            parent = parent.get(step) if isinstance(parent, Mapping) else None
        if not isinstance(parent, Mapping) or row.path[-1] not in parent:
            continue
        if betas is None:
            betas = betas_of(protocol, body, headers)
        if row.beta.lower() in betas:
            continue
        shown = list(row.path)
        kind = parent.get("type")
        if row.tagged and isinstance(kind, str):
            shown.insert(len(shown) - 1, kind)
        text = EXTRA.format(path=".".join(shown))
        return BEDROCK_WRAP.format(text=text) if protocol in BEDROCK_PROTOCOLS else text
    return None
