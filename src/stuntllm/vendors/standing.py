"""What a request with no directive is answered with, once providers are declared.

Traffic from real clients carries no directive, and the fixed default of 10 input tokens and 5
output tokens would make every request cost the same: that would hide a wrong rate or a wrong
cache field. So a request with no directive is answered as a vendor would, from what was sent:

- its input is counted as `cache: "auto"` counts it, from the prompt, the way the vendor's
  prompt cache reads it (`core.prompt_cache`), and a count of tokens answers that same count;
- its output is the least of the limit the request names and the `[usage]` table's `output`,
  and with no limit in the request the table's own; with thinking or reasoning on, the table's
  `reasoning_share` of that output is reasoning.

Every rule is deterministic, so the same request always reports the same usage. A key a
directive or the `[defaults]` table sets still wins, as a fixed value: the stand-in lies under
the defaults, key by key, so faults and retries can still be scripted for a whole run. A
request that carries a directive of its own is scripted as it always was.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.core.plan import RequestDescription
from stuntllm.vendors.models import Model, Usage

OPENAI_SHAPED = ("openai_chat", "openai_responses", "azure_openai")
"""The protocols whose effort says whether a reasoning model reasons."""

GEMINI_SHAPED = ("gemini", "vertex_ai")
"""The protocols whose budget says whether a thinking model thinks."""

LIMITS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
"""The answer's limit at the top of a body, by each protocol's name for it."""


def limit_of(body: Mapping[str, Any]) -> int | None:
    """The most tokens the request lets the answer have, by whichever name its protocol gives
    the limit; None when the request names none."""
    for name in LIMITS:
        if (found := _whole(body.get(name))) is not None:
            return found
    for place, names in (
        ("generationConfig", ("maxOutputTokens", "max_output_tokens")),
        ("inferenceConfig", ("maxTokens",)),
    ):
        config = body.get(place)
        if isinstance(config, Mapping):
            for name in names:
                if (found := _whole(config.get(name))) is not None:
                    return found
    return None


def reasoning_on(
    protocol: str,
    body: Mapping[str, Any],
    model: Model | None,
    description: RequestDescription,
) -> bool:
    """Whether the request has the model think, by the protocol's own switch.

    A reasoning model of OpenAI's reasons unless its effort says `none`; a thinking model of
    Google's unless its budget turns thinking off; every other protocol says so in the request
    description, from the request's own thinking switch.
    """
    if model is None:
        return description.reasoning.enabled
    if protocol in OPENAI_SHAPED:
        effort = body.get("reasoning_effort")
        config = body.get("reasoning")
        if protocol == "openai_responses" and isinstance(config, Mapping):
            effort = config.get("effort")
        return model.supports("reasoning") and effort != "none"
    if protocol in GEMINI_SHAPED:
        config = body.get("generationConfig")
        thinking = config.get("thinkingConfig") if isinstance(config, Mapping) else None
        if isinstance(thinking, Mapping):
            for name in ("thinkingBudget", "thinking_budget"):
                if name in thinking:
                    return model.supports("reasoning") and thinking[name] != 0
        return model.supports("reasoning")
    return description.reasoning.enabled


def stand_in(
    protocol: str,
    body: Mapping[str, Any],
    model: Model | None,
    usage: Usage,
    description: RequestDescription,
) -> dict[str, Any]:
    """The directive a request with none is answered by, as the keys a test would write: the
    input counted from the prompt, and the output, the reasoning and the text the `[usage]`
    table and the request's own limit decide."""
    limit = limit_of(body)
    output = usage.output if limit is None else min(limit, usage.output)
    if reasoning_on(protocol, body, model, description):
        reasoning = round(output * usage.reasoning_share)
    else:
        reasoning = 0
    return {"cache": "auto", "output": output, "reasoning": reasoning}


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value
