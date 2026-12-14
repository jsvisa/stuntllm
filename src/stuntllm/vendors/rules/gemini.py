"""Google's thinking rules: the budget a Gemini model thinks within.

The `thinkingBudget` of `generationConfig.thinkingConfig` guides how many tokens a model
spends thinking. Each model takes a range of its own; `-1` turns dynamic thinking on, the
model setting its budget; and `0` turns thinking off where the model can be turned off, which
is not everywhere. The 2.5 series takes a budget and no `thinkingLevel`; the models numbered 3
and 4 take a level instead.

The rules and the ranges, from Google's documentation
(https://ai.google.dev/gemini-api/docs/generate-content/thinking, "Thinking budgets" and
"Thinking levels"). The 400 bodies that carry them are not published, so the three refusals
below are the mock's wording inside Google's error.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.vendors.models import Model

DYNAMIC = -1
"""The budget that lets the model decide."""

LEVEL = (
    "generationConfig.thinkingConfig.thinkingLevel: this model takes a thinkingBudget, not a "
    "thinkingLevel"
)
OFF = (
    "generationConfig.thinkingConfig.thinkingBudget: thinking cannot be turned off on this "
    "model. Use -1 for dynamic thinking, or a budget from {least} to {most}; got 0"
)
RANGE = (
    "generationConfig.thinkingConfig.thinkingBudget: {budget} is outside the range this model "
    "takes, {least} to {most}. Use -1 for dynamic thinking{off}"
)


def thinking(protocol: str, body: Mapping[str, Any], model: Model) -> str | None:
    """A model that thinks within a budget: the budget is `-1`, or `0` where thinking can be
    turned off, or inside the range its table gives."""
    config = body.get("generationConfig")
    fields = config.get("thinkingConfig") if isinstance(config, Mapping) else None
    if not isinstance(fields, Mapping):
        return None
    if _either(fields, "thinkingLevel") is not None:
        return LEVEL
    budget = _either(fields, "thinkingBudget")
    span = model.budget()
    if budget is None or span is None:
        return None
    least, most = span
    if budget == DYNAMIC:
        return None
    if not isinstance(budget, int) or isinstance(budget, bool):
        return None  # The schema refuses a budget that is not a whole number.
    # Whether thinking can be turned off: the flag says when the table sets it, and else a
    # range that starts at 0 does.
    can_turn_off = model.switch("thinking_off")
    if can_turn_off is None:
        can_turn_off = least == 0
    if budget == 0:
        return None if can_turn_off else OFF.format(least=least, most=most)
    if not least <= budget <= most:
        return RANGE.format(
            budget=budget,
            least=least,
            most=most,
            off=", or 0 to turn thinking off" if can_turn_off else "",
        )
    return None


def _either(fields: Mapping[str, Any], camel: str) -> Any:
    """A field under either spelling, the REST name or the SDK's snake case."""
    snake = _snake(camel)
    for name in (camel, snake):
        if name in fields:
            return fields[name]
    return None


def _snake(camel: str) -> str:
    return "".join("_" + letter.lower() if letter.isupper() else letter for letter in camel)
