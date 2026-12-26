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

Another account. https://platform.claude.com/docs/en/build-with-claude/preserved-thinking
("Accounts and cloud platforms"): the blocks of some models work only in the account that
produced them, and in any other the API drops them; the request does not fail. With
`partition_by_credential` each credential is an account, and `without_foreign` drops such a
block. The page lists the models that are bound (Fable 5.2, Mythos 5.2, Opus 5.6, Sonnet 5.6,
Sonnet 5.5, Haiku 5.5); the other models it speaks of are `PORTABLE`. INFERRED: the block of a
model it says nothing of is dropped too.

A real vendor's block. The mock cannot tell a signature Anthropic made from garbage, so it is
class B like any other. With `accept_vendor_signatures`, for conversations recorded from the
real API, one that does not claim to be the mock's is taken when it has a signature's form.
"""

from __future__ import annotations

import binascii
import re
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


PORTABLE = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-mythos-5-1",
        "claude-mythos-5",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5",
        "claude-sonnet-4",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-opus-4-5",
        "claude-opus-4-1",
        "claude-opus-4",
        "claude-haiku-4-5",
    }
)
"""The models whose thinking blocks another account reads."""

MODEL_NAME = re.compile(r"claude-(?:fable|mythos|opus|sonnet|haiku)-\d+(?:[-.]\d{1,2}(?!\d))?")
"""A model's family and version inside whatever id names it: a dated one, Bedrock's, Vertex
AI's."""

EARLIER = ("claude-3-", "claude-mythos-preview")
"""Names of older models, which do not read as `MODEL_NAME` does."""


def portable(model: str) -> bool:
    """Whether a block this model produced works in another account."""
    if any(name in model for name in EARLIER):
        return True
    found = MODEL_NAME.search(model)
    return found is not None and found[0].replace(".", "-") in PORTABLE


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


def _vendor_shaped(signature: str) -> bool:
    """Whether a signature could be a vendor's: not one that claims to be the mock's, and
    base64, as every signature Anthropic sends is."""
    if not signature or signature.startswith(signatures.SIGNATURE_PREFIX):
        return False
    try:
        binascii.a2b_base64(signature, strict_mode=True)
    except ValueError:  # binascii.Error is one, and so is text that is not ASCII
        return False
    return True


def forged(protocol: str, body: Mapping[str, Any], vendor_signatures: bool = False) -> str | None:
    """The refusal for the first replayed thinking block the model will not take, or None.

    Only the assistant's messages are read, as the model does. A block that is bound to
    another prefix is passed over when the request asks for it to be dropped, and with
    `vendor_signatures` one a real vendor may have signed is too: neither its text nor its
    prefix can be checked.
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
            if signed is None or (vendor_signatures and _vendor_shaped(signed[1])):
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


def without_foreign(
    protocol: str, body: Mapping[str, Any], credential: str
) -> tuple[Mapping[str, Any], int]:
    """The body as the model reads it under `credential`, and how many thinking blocks of
    another account were left out of it. A signature that is not the mock's is left in:
    refusing it is `forged`'s business."""
    messages = body.get("messages")
    if protocol not in PROTOCOLS or not isinstance(messages, list):
        return body, 0
    read: list[Any] = []
    dropped = 0
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, list) and message.get("role") == "assistant":
            kept = [block for block in content if not _foreign(protocol, block, credential)]
            dropped += len(content) - len(kept)
            message = {**message, "content": kept}
        read.append(message)
    return ({**body, "messages": read}, dropped) if dropped else (body, 0)


def _foreign(protocol: str, block: Any, credential: str) -> bool:
    signed = _thinking_signature(protocol, block)
    maker = None if signed is None else signatures.maker_of(signed[1])
    return maker is not None and maker[0] != credential and not portable(maker[1])


def replayed(protocol: str, body: Mapping[str, Any], model: Model) -> str | None:
    """The `anthropic-signatures` pack: `forged`, for a model that takes nothing else of an
    `anthropic-*` pack. It needs no flag, and `block_binding` no beta."""
    return forged(protocol, body)
