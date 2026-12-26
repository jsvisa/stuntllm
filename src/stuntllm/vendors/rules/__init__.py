"""The rule packs a model table may list, by name.

A rule pack is one model family's rules: what a request for one of its models may carry, as
combinations a schema cannot say. Each module here holds one family's packs. A pack is a
function of the protocol a request is written in, its body, and the model's flags; it returns
what the vendor refuses, in the vendor's own words, or None when the vendor takes the request.

`PACKS` names every pack a table may list, and `refusal` applies a model's packs to a request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from stuntllm.specs.tool_pairing import chat_problems
from stuntllm.vendors.models import Model
from stuntllm.vendors.rules import anthropic, betas, gemini, openai, signatures

Rule = Callable[[str, Mapping[str, Any], Model], str | None]
"""One rule pack: the protocol, the body and the model in; the refusal or None out."""

SIGNATURES = "anthropic-signatures"
"""The check of replayed thinking signatures alone, without what else an `anthropic-*` pack
brings: the beta gate and the thinking rules."""

PACKS: dict[str, Rule] = {
    SIGNATURES: signatures.replayed,
    "anthropic-thinking-budget": anthropic.thinking_budget,
    "anthropic-thinking-adaptive": anthropic.thinking_adaptive,
    "openai-reasoning": openai.reasoning,
    "gemini-thinking": gemini.thinking,
}
"""Every rule pack a model table may list, by name."""

MESSAGES_PROTOCOLS = ("anthropic_messages", "bedrock_invoke", "vertex_ai")
"""The protocols that carry the Messages body's `messages`."""

OPENAI_CHAT_PROTOCOLS = ("openai_chat", "azure_openai")
"""The protocols that carry Chat Completions' `messages` to a model of OpenAI's."""

NO_SYSTEM_MESSAGE = "role 'system' is not supported on this model"


def refusal(
    protocol: str,
    body: Mapping[str, Any],
    model: Model,
    headers: Sequence[tuple[str, str]] = (),
    *,
    vendor_signatures: bool = False,
) -> str | None:
    """What the model's rule packs refuse in a request, or None when they take it.

    The packs are read in the order the table lists them, and the first refusal is the one
    named: a vendor names the first thing wrong, not every one. A model that lists any
    `anthropic-*` pack but `anthropic-signatures` is an Anthropic model, so a field it reads
    only under a beta (`betas.GATED`) is checked first, against the betas the request carries:
    that is validation of the body's names, which comes before the combinations the packs check. A
    replayed thinking block whose signature is forged, or bound to another prefix, is refused
    next (`signatures.forged`).
    A `system` turn for a model that says it takes none is refused for every model, packs or
    not (`supports_mid_conversation_system`).
    A model that lists any `openai-*` pack is OpenAI's, and its Chat Completions `tool`
    messages must pair with the calls (`specs.tool_pairing`). Other OpenAI-compatible models
    are not held to it: providers differ.
    `headers` are the request's, names lower-cased; only Messages carries betas there.
    With `vendor_signatures` a thinking signature that is not the mock's is checked for its form
    alone (`signatures.forged`).
    """
    anthropic_model = any(
        pack.startswith("anthropic-") and pack != SIGNATURES for pack in model.rules
    )
    if anthropic_model:
        found = betas.gated(protocol, body, headers)
        if found is not None:
            return found
    if _refused_system_message(protocol, body, model):
        return NO_SYSTEM_MESSAGE
    if anthropic_model:
        found = signatures.forged(protocol, body, vendor_signatures)
        if found is not None:
            return found
    if protocol in OPENAI_CHAT_PROTOCOLS and any(
        pack.startswith("openai-") for pack in model.rules
    ):
        found = chat_problems(body)
        if found is not None:
            return found
    for pack in model.rules:
        if pack == SIGNATURES:
            found = signatures.forged(protocol, body, vendor_signatures)
        else:
            found = PACKS[pack](protocol, body, model)
        if found is not None:
            return found
    return None


def _refused_system_message(protocol: str, body: Mapping[str, Any], model: Model) -> bool:
    """A `system` turn for a model whose `supports_mid_conversation_system` is false. A model
    that says nothing of it takes one: a deployment with no flags refuses nothing."""
    if protocol not in MESSAGES_PROTOCOLS or model.switch("mid_conversation_system") is not False:
        return False
    messages = body.get("messages")
    return isinstance(messages, list) and any(
        isinstance(message, Mapping) and message.get("role") == "system" for message in messages
    )
