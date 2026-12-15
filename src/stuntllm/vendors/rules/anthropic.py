"""Anthropic's thinking rules: a model that thinks against a budget, and one that adapts.

Claude thinks in two modes, and a model takes one or the other or both, which is what its
table says by listing a pack. `thinking_budget` is for a model that takes extended thinking,
`thinking.type: "enabled"` with a `budget_tokens`; `thinking_adaptive` for one that takes
adaptive thinking, `thinking.type: "adaptive"`, steered by `output_config.effort`. A model
that takes both lists both.

The rules, from Anthropic's documentation:

- `budget_tokens` has a minimum of 1,024 and must be less than `max_tokens`
  (https://platform.claude.com/docs/en/build-with-claude/extended-thinking, "Budget rules and
  tuning"; https://docs.aws.amazon.com/bedrock/latest/userguide/claude-messages-extended-thinking.html).
- While thinking is on, `temperature` may only be 1
  (https://platform.claude.com/docs/en/build-with-claude/thinking, "Thinking and the context
  window").
- A model that supports only extended thinking rejects `adaptive`, and one numbered 4.7 or
  later rejects `enabled`
  (https://platform.claude.com/docs/en/api/errors, "Extended thinking not supported" and
  "Adaptive thinking not supported").
- The effort levels are `low`, `medium`, `high`, then `xhigh` and `max` where the model has
  them (https://platform.claude.com/docs/en/build-with-claude/effort, "Effort levels").
- On some models a non-default `temperature`, `top_p` or `top_k` is a 400 on every request
  (https://platform.claude.com/docs/en/build-with-claude/thinking, "Thinking and the context
  window"); the model's `supports_sampling_params` flag says so.

Most of the refusals below are quoted from those pages or from 400 bodies published in
issue trackers. Three are the mock's own wording, where no published body names the text, and
each says so beside it.

Bedrock carries the same body: Converse keeps the model's own fields in
`additionalModelRequestFields` and its limit in `inferenceConfig.maxTokens`, so a Converse
request is read as the Messages body it stands for (`converse_view`), and InvokeModel takes
the Messages body as it is.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.vendors.models import Model

MIN_BUDGET = 1024
"""The smallest budget extended thinking takes."""

TOO_SMALL = "budget_tokens must be greater than or equal to 1024"
"""The mock's wording: the rule is documented, the 400 body that carries it is not published."""

NO_BUDGET = "thinking.budget_tokens: Field required"
"""pydantic's wording for a field left out, as the Messages API names one."""

OVER_MAX = "`max_tokens` must be greater than `thinking.budget_tokens`."
"""As a 400 body carries it, on every platform."""

TEMPERATURE = "`temperature` may only be set to 1 when thinking is enabled."
"""The first sentence of the 400 body; the rest is a link into the documentation."""

ADAPTIVE_UNSUPPORTED = "adaptive thinking is not supported on this model"
ENABLED_UNSUPPORTED = (
    '"thinking.type.enabled" is not supported for this model. Use "thinking.type.adaptive" '
    'and "output_config.effort" to control thinking behavior.'
)
EFFORT_UNSUPPORTED = "output_config.effort: Extra inputs are not permitted"
"""The mock's wording, pydantic's for a field the request does not take: the model has no
`output_config` to set an effort in."""

SAMPLING = "{name}: Extra inputs are not permitted"
"""The mock's wording for a sampling parameter on a model whose `supports_sampling_params` is
false: the rule is documented, the 400 body that carries it is not published."""

BUDGET = "anthropic-thinking-budget"
ADAPTIVE = "anthropic-thinking-adaptive"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
"""The ladder, in the order the effort page lists it."""


def converse_view(body: Mapping[str, Any]) -> dict[str, Any]:
    """A Converse request as the Messages request it carries: `additionalModelRequestFields`,
    with the answer's limit under the name Messages gives it. Thinking rides in the former
    and `max_tokens` in the latter, so the rules read the two as one."""
    fields = body.get("additionalModelRequestFields")
    view: dict[str, Any] = dict(fields) if isinstance(fields, Mapping) else {}
    config = body.get("inferenceConfig")
    if "max_tokens" not in view and isinstance(config, Mapping):
        view["max_tokens"] = config.get("maxTokens")
    return view


def _view(protocol: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
    if protocol == "bedrock_converse":
        return converse_view(body)
    return body


def _thinking(body: Mapping[str, Any]) -> tuple[Any, str | None]:
    """The `thinking` object and its `type`, or None where there is none."""
    thinking = body.get("thinking")
    if not isinstance(thinking, Mapping):
        return None, None
    kind = thinking.get("type")
    return thinking, kind if isinstance(kind, str) else None


def thinking_budget(protocol: str, body: Mapping[str, Any], model: Model) -> str | None:
    """A model that thinks against a budget: `thinking.type: "enabled"`."""
    body = _view(protocol, body)
    thinking, kind = _thinking(body)
    if kind == "adaptive":
        # A model that takes both lists both packs, and the other says nothing of `adaptive`.
        return None if ADAPTIVE in model.rules else ADAPTIVE_UNSUPPORTED
    if kind != "enabled":
        return _sampling(body, model)
    budget = thinking.get("budget_tokens")
    if budget is None:
        return NO_BUDGET
    if _whole(budget) is None or budget < MIN_BUDGET:
        return TOO_SMALL
    limit = _whole(body.get("max_tokens"))
    if limit is not None and budget >= limit:
        return OVER_MAX
    return _while_thinking(body, model)


def thinking_adaptive(protocol: str, body: Mapping[str, Any], model: Model) -> str | None:
    """A model that thinks adaptively: `thinking.type: "adaptive"`, steered by effort."""
    body = _view(protocol, body)
    _, kind = _thinking(body)
    if kind == "enabled" and BUDGET not in model.rules:
        return ENABLED_UNSUPPORTED
    found = (
        _while_thinking(body, model) if kind in ("enabled", "adaptive") else _sampling(body, model)
    )
    if found is not None:
        return found
    config = body.get("output_config")
    if not isinstance(config, Mapping) or "effort" not in config:
        return None
    if not model.supports("output_config"):
        return EFFORT_UNSUPPORTED
    efforts = efforts_of(model)
    if config["effort"] not in efforts:
        return f"output_config.effort: Input should be {_or(efforts)}"
    return None


def efforts_of(model: Model) -> tuple[str, ...]:
    """The effort levels the model takes: those its table lists, else the ladder less the
    ones its flags do not vouch for. `low` is every effort model's; `xhigh` and `max` are not.
    """
    listed = model.efforts()
    if listed is not None:
        return listed
    return tuple(
        effort
        for effort in EFFORTS
        if effort not in ("xhigh", "max") or model.supports(f"{effort}_reasoning_effort")
    )


def _while_thinking(body: Mapping[str, Any], model: Model) -> str | None:
    """What is refused once thinking is on: any sampling parameter a model takes none of, and
    a `temperature` other than 1 on every model."""
    if (found := _sampling(body, model)) is not None:
        return found
    temperature = body.get("temperature")
    if temperature is not None and temperature != 1:
        return TEMPERATURE
    return None


def _sampling(body: Mapping[str, Any], model: Model) -> str | None:
    """A model whose `supports_sampling_params` is false takes none, thinking or not."""
    if model.switch("sampling_params") is not False:
        return None
    for name in ("temperature", "top_p", "top_k"):
        if name in body:
            return SAMPLING.format(name=name)
    return None


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _or(values: tuple[str, ...]) -> str:
    """A few names as pydantic lists them: `'low'`, `'low' or 'high'`,
    `'low', 'medium' or 'high'`."""
    if len(values) == 1:
        return f"'{values[0]}'"
    return ", ".join(f"'{value}'" for value in values[:-1]) + f" or '{values[-1]}'"
