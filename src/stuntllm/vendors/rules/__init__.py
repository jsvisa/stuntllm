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

from stuntllm.vendors.models import Model
from stuntllm.vendors.rules import anthropic, betas, gemini, openai, signatures

Rule = Callable[[str, Mapping[str, Any], Model], str | None]
"""One rule pack: the protocol, the body and the model in; the refusal or None out."""

PACKS: dict[str, Rule] = {
    "anthropic-thinking-budget": anthropic.thinking_budget,
    "anthropic-thinking-adaptive": anthropic.thinking_adaptive,
    "openai-reasoning": openai.reasoning,
    "gemini-thinking": gemini.thinking,
}
"""Every rule pack a model table may list, by name."""


def refusal(
    protocol: str,
    body: Mapping[str, Any],
    model: Model,
    headers: Sequence[tuple[str, str]] = (),
) -> str | None:
    """What the model's rule packs refuse in a request, or None when they take it.

    The packs are read in the order the table lists them, and the first refusal is the one
    named: a vendor names the first thing wrong, not every one. A model that lists any
    `anthropic-*` pack is an Anthropic model, so a field it reads only under a beta
    (`betas.GATED`) is checked first, against the betas the request carries: that is
    validation of the body's names, which comes before the combinations the packs check. A
    replayed thinking block whose signature is forged, or bound to another prefix, is refused
    next (`signatures.forged`).
    `headers` are the request's, names lower-cased; only Messages carries betas there.
    """
    if any(pack.startswith("anthropic-") for pack in model.rules):
        found = betas.gated(protocol, body, headers)
        if found is not None:
            return found
        found = signatures.forged(protocol, body)
        if found is not None:
            return found
    for pack in model.rules:
        found = PACKS[pack](protocol, body, model)
        if found is not None:
            return found
    return None
