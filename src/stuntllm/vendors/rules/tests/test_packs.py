"""Each rule pack alone: every rule, its boundary, and the words it is refused in."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.vendors.models import Model
from stuntllm.vendors.rules import PACKS, refusal
from stuntllm.vendors.rules.anthropic import (
    ADAPTIVE,
    ADAPTIVE_UNSUPPORTED,
    BUDGET,
    EFFORT_UNSUPPORTED,
    ENABLED_UNSUPPORTED,
    NO_BUDGET,
    OVER_MAX,
    TEMPERATURE,
    TOO_SMALL,
    converse_view,
    efforts_of,
)
from stuntllm.vendors.rules.gemini import LEVEL, OFF
from stuntllm.vendors.rules.openai import MAX_TOKENS

LEGACY = Model(id="claude-legacy", rules=(BUDGET,), flags={"supports_reasoning": True})
ADAPTIVE_ONLY = Model(
    id="claude-adaptive",
    rules=(ADAPTIVE,),
    flags={"supports_output_config": True, "reasoning_effort": ("low", "medium", "high")},
)
BOTH = Model(id="claude-both", rules=(ADAPTIVE, BUDGET), flags={"supports_output_config": True})
STRICT = Model(id="claude-strict", rules=(ADAPTIVE,), flags={"supports_sampling_params": False})
REASONING = Model(
    id="gpt-test",
    rules=("openai-reasoning",),
    flags={"supports_reasoning": True, "supports_minimal_reasoning_effort": True},
)
PLAIN = Model(id="gpt-plain", rules=("openai-reasoning",))
FLASH = Model(
    id="gemini-flash",
    rules=("gemini-thinking",),
    flags={"thinking_budget": (512, 24576), "supports_thinking_off": True},
)
PRO = Model(id="gemini-pro", rules=("gemini-thinking",), flags={"thinking_budget": (128, 32768)})


def budget(value: Any, **body: Any) -> dict[str, Any]:
    return {"thinking": {"type": "enabled", "budget_tokens": value}, **body}


def adaptive(**body: Any) -> dict[str, Any]:
    return {"thinking": {"type": "adaptive"}, **body}


def gemini(**thinking: Any) -> dict[str, Any]:
    return {"generationConfig": {"thinkingConfig": dict(thinking)}}


# --- Anthropic: extended thinking against a budget ---


def test_a_budget_has_a_floor_and_stays_under_max_tokens() -> None:
    check = PACKS[BUDGET]
    assert check("anthropic_messages", budget(1023, max_tokens=4096), LEGACY) == TOO_SMALL
    assert check("anthropic_messages", budget(1024, max_tokens=4096), LEGACY) is None
    assert check("anthropic_messages", budget(1024, max_tokens=1024), LEGACY) == OVER_MAX
    assert check("anthropic_messages", budget(4096, max_tokens=4096), LEGACY) == OVER_MAX
    assert check("anthropic_messages", budget(4095, max_tokens=4096), LEGACY) is None
    # With no limit to compare against, as in a count of tokens, the budget is not judged.
    assert check("anthropic_messages", budget(1), LEGACY) == TOO_SMALL
    assert check("anthropic_messages", budget(4096), LEGACY) is None


def test_thinking_needs_a_budget_and_allows_one_temperature() -> None:
    check = PACKS[BUDGET]
    without = {"thinking": {"type": "enabled"}, "max_tokens": 4096}
    assert check("anthropic_messages", without, LEGACY) == NO_BUDGET
    hot = budget(1024, max_tokens=4096, temperature=0.5)
    assert check("anthropic_messages", hot, LEGACY) == TEMPERATURE
    cool = budget(1024, max_tokens=4096, temperature=1)
    assert check("anthropic_messages", cool, LEGACY) is None
    # With thinking off, any temperature is taken.
    assert check("anthropic_messages", {"temperature": 0, "top_k": 5}, LEGACY) is None
    assert check("anthropic_messages", {"thinking": {"type": "disabled"}}, LEGACY) is None


def test_a_model_that_thinks_only_against_a_budget_refuses_adaptive_thinking() -> None:
    check = PACKS[BUDGET]
    assert check("anthropic_messages", adaptive(), LEGACY) == ADAPTIVE_UNSUPPORTED
    # One that takes both says nothing of it here: the other pack reads the request.
    assert check("anthropic_messages", adaptive(), BOTH) is None


# --- Anthropic: adaptive thinking, steered by effort ---


def test_a_model_that_thinks_only_adaptively_refuses_a_budget() -> None:
    check = PACKS[ADAPTIVE]
    assert check("anthropic_messages", budget(1024, max_tokens=4096), ADAPTIVE_ONLY) == (
        ENABLED_UNSUPPORTED
    )
    assert check("anthropic_messages", budget(1024, max_tokens=4096), BOTH) is None
    assert check("anthropic_messages", adaptive(max_tokens=4096), ADAPTIVE_ONLY) is None
    assert check("anthropic_messages", {}, ADAPTIVE_ONLY) is None


@pytest.mark.parametrize(
    ("effort", "refused"),
    [("low", False), ("medium", False), ("high", False), ("xhigh", True), ("max", True)],
)
def test_the_effort_has_to_be_a_level_the_model_takes(effort: str, refused: bool) -> None:
    check = PACKS[ADAPTIVE]
    body = {"output_config": {"effort": effort}}
    found = check("anthropic_messages", body, ADAPTIVE_ONLY)
    assert (found is not None) is refused
    if refused:
        assert found == "output_config.effort: Input should be 'low', 'medium' or 'high'"


def test_efforts_come_from_the_table_or_from_the_flags() -> None:
    assert efforts_of(ADAPTIVE_ONLY) == ("low", "medium", "high")
    assert efforts_of(BOTH) == ("low", "medium", "high")
    flagged = Model(id="m", flags={"supports_max_reasoning_effort": True})
    assert efforts_of(flagged) == ("low", "medium", "high", "max")
    assert efforts_of(Model(id="m")) == ("low", "medium", "high")


def test_a_model_without_output_config_takes_no_effort() -> None:
    check = PACKS[ADAPTIVE]
    bare = Model(id="m", rules=(ADAPTIVE,))
    assert check("anthropic_messages", {"output_config": {"effort": "high"}}, bare) == (
        EFFORT_UNSUPPORTED
    )
    assert check("anthropic_messages", {"output_config": {"effort": "high"}}, BOTH) is None


def test_a_model_that_takes_no_sampling_parameters_refuses_them_thinking_or_not() -> None:
    check = PACKS[ADAPTIVE]
    for body in ({"temperature": 0.7}, {"top_p": 0.9}, {"top_k": 40}):
        assert check("anthropic_messages", body, STRICT) is not None
        assert check("anthropic_messages", adaptive(**body), STRICT) is not None
    assert check("anthropic_messages", adaptive(), STRICT) is None
    assert check("anthropic_messages", {"temperature": 0.7}, ADAPTIVE_ONLY) is None
    # A flag set to true is not a refusal, and no flag at all is not one either.
    loose = Model(id="m", rules=(ADAPTIVE,), flags={"supports_sampling_params": True})
    assert check("anthropic_messages", {"temperature": 0.7}, loose) is None


# --- Bedrock: the same rules through Converse and InvokeModel ---


def test_converse_is_read_as_the_messages_body_it_carries() -> None:
    converse = {
        "messages": [],
        "inferenceConfig": {"maxTokens": 1024},
        "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    }
    assert PACKS[BUDGET]("bedrock_converse", converse, LEGACY) == OVER_MAX
    assert converse_view(converse)["max_tokens"] == 1024
    assert converse_view({"messages": []}) == {}
    # InvokeModel takes the Messages body as it is.
    invoke = {"anthropic_version": "bedrock-2023-05-31", **budget(512, max_tokens=4096)}
    assert PACKS[BUDGET]("bedrock_invoke", invoke, LEGACY) == TOO_SMALL


# --- OpenAI: a reasoning model ---


def test_a_reasoning_model_takes_max_completion_tokens_and_the_default_sampling() -> None:
    check = PACKS["openai-reasoning"]
    assert check("openai_chat", {"max_tokens": 64}, REASONING) == MAX_TOKENS
    assert check("openai_chat", {"max_completion_tokens": 64}, REASONING) is None
    assert check("openai_chat", {"temperature": 0.5}, REASONING) == (
        "Unsupported value: 'temperature' does not support 0.5 with this model. "
        "Only the default (1) value is supported."
    )
    assert check("openai_chat", {"top_p": 0.9}, REASONING) == (
        "Unsupported value: 'top_p' does not support 0.9 with this model. "
        "Only the default (1) value is supported."
    )
    assert check("openai_chat", {"temperature": 1, "top_p": 1}, REASONING) is None
    loose = Model(id="m", flags={"supports_reasoning": True, "supports_sampling_params": True})
    assert check("openai_chat", {"temperature": 0.5}, loose) is None
    # A model that does not reason takes the old limit and any sampling.
    assert check("openai_chat", {"max_tokens": 64, "temperature": 0}, PLAIN) is None


def test_the_effort_values_are_the_models_own() -> None:
    check = PACKS["openai-reasoning"]
    assert check("openai_chat", {"reasoning_effort": "minimal"}, REASONING) is None
    assert check("openai_chat", {"reasoning_effort": "xhigh"}, REASONING) == (
        "Unsupported value: 'reasoning_effort' does not support 'xhigh' with this model. "
        "Supported values are: 'minimal', 'low', 'medium', and 'high'."
    )
    # A model that does not reason takes no effort at all.
    assert check("openai_chat", {"reasoning_effort": "low"}, PLAIN) == (
        "Unsupported parameter: 'reasoning_effort' is not supported with this model."
    )
    assert check("openai_chat", {}, PLAIN) is None


def test_the_responses_api_spells_the_effort_another_way() -> None:
    check = PACKS["openai-reasoning"]
    assert check("openai_responses", {"reasoning": {"effort": "low"}}, REASONING) is None
    assert check("openai_responses", {"reasoning": {"effort": "none"}}, REASONING) == (
        "Unsupported value: 'reasoning.effort' does not support 'none' with this model. "
        "Supported values are: 'minimal', 'low', 'medium', and 'high'."
    )
    assert check("openai_responses", {"reasoning": {"effort": "low"}}, PLAIN) == (
        "Unsupported parameter: 'reasoning.effort' is not supported with this model."
    )
    # Its limit was always `max_output_tokens`, so nothing is renamed there.
    assert check("openai_responses", {"max_output_tokens": 64}, REASONING) is None


# --- Gemini: a budget ---


@pytest.mark.parametrize(
    ("model", "thinking", "refused"),
    [
        (PRO, {"thinkingBudget": 0}, OFF),
        (FLASH, {"thinkingBudget": 0}, None),
        (PRO, {"thinkingBudget": -1}, None),
        (FLASH, {"thinkingBudget": -1}, None),
        (PRO, {"thinkingBudget": 128}, None),
        (PRO, {"thinkingBudget": 32768}, None),
        (PRO, {"thinkingBudget": 127}, "range"),
        (FLASH, {"thinkingBudget": 511}, "range"),
        (FLASH, {"thinkingBudget": 24577}, "range"),
        (FLASH, {"thinking_budget": 100}, "range"),
        (PRO, {"includeThoughts": True}, None),
    ],
)
def test_a_budget_is_dynamic_off_or_inside_the_models_range(
    model: Model, thinking: dict[str, Any], refused: str | None
) -> None:
    found = PACKS["gemini-thinking"]("gemini", gemini(**thinking), model)
    if refused is None:
        assert found is None
    elif refused == "range":
        assert found is not None
        assert "is outside the range this model takes" in found
    else:
        assert found == refused.format(least=128, most=32768)


def test_the_range_message_names_the_range_and_whether_thinking_can_be_turned_off() -> None:
    check = PACKS["gemini-thinking"]
    assert check("gemini", gemini(thinkingBudget=100), FLASH) == (
        "generationConfig.thinkingConfig.thinkingBudget: 100 is outside the range this model "
        "takes, 512 to 24576. Use -1 for dynamic thinking, or 0 to turn thinking off"
    )
    assert check("gemini", gemini(thinkingBudget=100), PRO) == (
        "generationConfig.thinkingConfig.thinkingBudget: 100 is outside the range this model "
        "takes, 128 to 32768. Use -1 for dynamic thinking"
    )


def test_a_model_on_a_budget_takes_no_thinking_level() -> None:
    for spelling in ({"thinkingLevel": "low"}, {"thinking_level": "low"}):
        assert PACKS["gemini-thinking"]("gemini", gemini(**spelling), PRO) == LEVEL
    # A range that starts at 0 says thinking can be turned off, with no flag to say so.
    zero = Model(id="m", flags={"thinking_budget": (0, 24576)})
    assert PACKS["gemini-thinking"]("gemini", gemini(thinkingBudget=0), zero) is None
    kept = Model(id="m", flags={"thinking_budget": (0, 10), "supports_thinking_off": False})
    assert PACKS["gemini-thinking"]("gemini", gemini(thinkingBudget=0), kept) == (
        OFF.format(least=0, most=10)
    )


# --- the packs together ---


def test_the_first_refusal_of_a_models_packs_is_the_one_named() -> None:
    body = budget(1024, max_tokens=1024, output_config={"effort": "max"})
    # The packs are read in the order the table lists them.
    assert refusal("anthropic_messages", body, BOTH) == (
        "output_config.effort: Input should be 'low', 'medium' or 'high'"
    )
    budget_first = Model(id="m", rules=(BUDGET, ADAPTIVE), flags={"supports_output_config": True})
    assert refusal("anthropic_messages", body, budget_first) == OVER_MAX
    # With no pack listed, nothing is checked; with no thinking, only the sampling rules.
    assert refusal("anthropic_messages", body, Model(id="m")) is None
    assert refusal("anthropic_messages", {"max_tokens": 5}, LEGACY) is None
    assert set(PACKS) == {
        "anthropic-signatures",
        "anthropic-thinking-adaptive",
        "anthropic-thinking-budget",
        "gemini-thinking",
        "openai-reasoning",
    }
