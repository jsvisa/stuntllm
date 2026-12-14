"""OpenAI's reasoning rules: what a reasoning model takes, and what only it takes.

The rules, from OpenAI's documentation and from 400 bodies published in issue trackers:

- A reasoning model takes `max_completion_tokens`, not `max_tokens`, and refuses the other
  by name (https://developers.openai.com/api/docs/guides/token-counting, where the reasoning
  models are said to take `max_completion_tokens`).
- It takes `temperature` and `top_p` at their default of 1 only.
- `reasoning_effort` is model-dependent: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`
  and `max`, "some models support only a subset"
  (https://developers.openai.com/api/docs/guides/reasoning, "Reasoning effort").
- A model that does not reason takes no `reasoning_effort` at all.

The refusals are quoted as 400 bodies carry them. A model's flags say which apply:
`supports_reasoning` makes it a reasoning model; the per-effort `supports_*` flags say which
efforts it takes unless its table lists `reasoning_effort` itself; and
`supports_sampling_params = true` says it takes sampling parameters all the same.

The Responses API spells the effort `reasoning.effort` and has always named its limit
`max_output_tokens`, so nothing is renamed there.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.vendors.models import Model

MAX_TOKENS = (
    "Unsupported parameter: 'max_tokens' is not supported with this model. "
    "Use 'max_completion_tokens' instead."
)
EFFORT_UNSUPPORTED = "Unsupported parameter: '{effort}' is not supported with this model."
EFFORT_VALUE = (
    "Unsupported value: '{effort}' does not support {value} with this model. "
    "Supported values are: {listed}."
)
SAMPLING_VALUE = (
    "Unsupported value: '{name}' does not support {value} with this model. "
    "Only the default (1) value is supported."
)
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""Every effort, in the order the 400 bodies list them."""


def reasoning(protocol: str, body: Mapping[str, Any], model: Model) -> str | None:
    """A reasoning model, by its flags: one that reasons takes some parameters and refuses
    others; one that does not refuse the effort itself."""
    limit: tuple[str, ...]
    effort: Any
    named: str
    if protocol == "openai_responses":
        effort, named, limit = _responses_effort(body), "reasoning.effort", ()
    else:
        effort, named, limit = body.get("reasoning_effort"), "reasoning_effort", ("max_tokens",)
    if not model.supports("reasoning"):
        return None if effort is None else EFFORT_UNSUPPORTED.format(effort=named)
    for name in limit:
        if name in body:
            return MAX_TOKENS
    if model.switch("sampling_params") is not True:
        for name in ("temperature", "top_p"):
            value = body.get(name)
            if value is not None and value != 1:
                return SAMPLING_VALUE.format(name=name, value=value)
    if effort is not None and effort not in efforts_of(model):
        return EFFORT_VALUE.format(
            effort=named, value=_shown(effort), listed=_listed(efforts_of(model))
        )
    return None


def efforts_of(model: Model) -> tuple[str, ...]:
    """The efforts the model takes: those its table lists, else the three every reasoning
    model takes with the ones its flags add."""
    listed = model.efforts()
    if listed is not None:
        return listed
    return tuple(
        effort
        for effort in EFFORTS
        if effort in ("low", "medium", "high") or model.supports(f"{effort}_reasoning_effort")
    )


def _responses_effort(body: Mapping[str, Any]) -> Any:
    config = body.get("reasoning")
    return config.get("effort") if isinstance(config, Mapping) else None


def _shown(value: Any) -> str:
    """A value as the 400 body shows it: text in quotes, a number as written."""
    return f"'{value}'" if isinstance(value, str) else str(value)


def _listed(values: tuple[str, ...]) -> str:
    """A few names as the 400 bodies list them: `'low', 'medium', and 'high'`."""
    if len(values) < 3:
        return " and ".join(f"'{value}'" for value in values)
    return ", ".join(f"'{value}'" for value in values[:-1]) + f", and '{values[-1]}'"
