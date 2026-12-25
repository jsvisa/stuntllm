"""A replayed thinking block whose signature the model refuses.

Anthropic signs each thinking block and checks the signature when the block comes back in a
later request. There are two distinct refusals, both a 400:

- Class B, forged: the signature is not one the model issued (changed bytes, garbage, a
  wrong format, or an edited block). The text names the block and nothing more.
- Class A, bound to a different conversation: the signature is genuine but the prompt prefix
  differs from the one the block was created with (`tools`, `system` or the earlier
  `messages`). With `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` the block
  is dropped and the request goes on; otherwise it is refused. A forged signature is never
  dropped, whatever the setting.

Wording. Confirmed from real Bedrock Converse calls (claude-opus-5-5, 2026-12-18):
class B is `messages.1.content.0: Invalid `signature` in `thinking` block`; class A is that
followed by the sentences in `BOUND` and, for a changed `tools` list, `TOOLS_DIFFER`.
INFERRED, not seen in a real sample: `SYSTEM_DIFFER` and `MESSAGES_DIFFER` (they follow the
pattern of `TOOLS_DIFFER`), and the text on Anthropic Messages and Bedrock InvokeModel, which
is assumed to be the Converse text without Bedrock's `The model returned the following errors:`
wrapper, inside each surface's own error envelope.

A block is read where the protocol keeps it: Messages and InvokeModel as a `thinking` content
block, Converse as `reasoningContent.reasoningText`. The signature binds the `tools`, `system`
and earlier `messages` the block was created under (`core.signatures`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.core import signatures
from stuntllm.vendors.models import Model
from stuntllm.vendors.rules.betas import BEDROCK_PROTOCOLS, BEDROCK_WRAP, PROTOCOLS, body_of

FORGED = "messages.{message}.content.{block}: Invalid `signature` in `thinking` block"
"""Class B. Confirmed on Bedrock Converse."""

BOUND = (
    ". The block is bound to a different conversation. Remove the block, or set "
    '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block". That setting requires '
    "the `thinking-binding-controls-2026-08-01` value in the `anthropic-beta` header. "
)
"""Class A, up to the reason. Confirmed on Bedrock Converse."""

TOOLS_DIFFER = "The `tools` list differs from the one this block was created with."
"""Confirmed on Bedrock Converse."""
SYSTEM_DIFFER = "The `system` prompt differs from the one this block was created with."
"""Inferred: the pattern of `TOOLS_DIFFER`."""
MESSAGES_DIFFER = "The earlier `messages` differ from the ones this block was created with."
"""Inferred: the pattern of `TOOLS_DIFFER`."""

REASONS = {"tools": TOOLS_DIFFER, "system": SYSTEM_DIFFER, "messages": MESSAGES_DIFFER}


def _thinking_signature(protocol: str, block: Any) -> tuple[str, str] | None:
    """The text and signature of a thinking block, or None for any other block, or one that
    carries no signature to check."""
    if not isinstance(block, Mapping):
        return None
    if protocol == "bedrock_converse":
        content = block.get("reasoningContent")
        found = content.get("reasoningText") if isinstance(content, Mapping) else None
    else:
        found = block if block.get("type") == "thinking" else None
    if not isinstance(found, Mapping):
        return None
    text = found.get("text" if protocol == "bedrock_converse" else "thinking")
    signature = found.get("signature")
    if not isinstance(text, str) or not isinstance(signature, str):
        return None
    return text, signature


def _drops(protocol: str, body: Mapping[str, Any]) -> bool:
    thinking = body_of(protocol, body).get("thinking")
    binding = thinking.get("block_binding") if isinstance(thinking, Mapping) else None
    return isinstance(binding, Mapping) and binding.get("prefix_mismatch_behavior") == "drop_block"


def forged(protocol: str, body: Mapping[str, Any]) -> str | None:
    """The refusal for the first replayed thinking block the model will not take, or None.

    Only the assistant's messages are read, as the model does. A block that is bound to
    another prefix is passed over when the request asks for it to be dropped.
    """
    if protocol not in PROTOCOLS:
        return None
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    drops = _drops(protocol, body)
    for number, message in enumerate(messages):
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, list) or message.get("role") != "assistant":
            continue
        for index, block in enumerate(content):
            signed = _thinking_signature(protocol, block)
            if signed is None:
                continue
            verdict = signatures.check(
                signed[1], signed[0], signatures.prefix_of(protocol, body, number)
            )
            if not verdict.forged and verdict.differs is None:
                continue
            text = FORGED.format(message=number, block=index)
            if not verdict.forged:
                if drops:
                    continue
                text += BOUND + REASONS[verdict.differs or "messages"]
            if protocol in BEDROCK_PROTOCOLS:
                return BEDROCK_WRAP.format(text=text)
            return text
    return None


def replayed(protocol: str, body: Mapping[str, Any], model: Model) -> str | None:
    """The `anthropic-signatures` pack: `forged`, for a model that takes nothing else of an
    `anthropic-*` pack. It needs no flag, and `block_binding` no beta."""
    return forged(protocol, body)
