"""The rule packs end to end: a gateway's translation mistakes meet the vendor's refusals.

The mock stands in for vendors whose models take thinking and reasoning parameters, and each
vendor's official SDK is the client: a refusal counts as right only when the SDK raises the
exception it raises for the vendor's, with the vendor's words in it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import anthropic
import botocore.exceptions
import httpx
import openai
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running

OVER_MAX = "`max_tokens` must be greater than `thinking.budget_tokens`."
TOO_SMALL = "budget_tokens must be greater than or equal to 1024"
TEMPERATURE = "`temperature` may only be set to 1 when thinking is enabled."
ENABLED_UNSUPPORTED = (
    '"thinking.type.enabled" is not supported for this model. Use "thinking.type.adaptive" and '
    '"output_config.effort" to control thinking behavior.'
)

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "models": {
            # Claude 4.5 and earlier: extended thinking against a budget, and only that.
            "claude-legacy": {"rules": ["anthropic-thinking-budget"]},
            # Claude 4.7 and later: adaptive thinking only, steered by effort.
            "claude-adaptive": {
                "rules": ["anthropic-thinking-adaptive"],
                "supports_output_config": True,
                "reasoning_effort": ["low", "medium", "high"],
            },
            # The same, on a model that takes no sampling parameter at all.
            "claude-strict": {
                "rules": ["anthropic-thinking-adaptive"],
                "supports_output_config": True,
                "supports_sampling_params": False,
            },
            # Claude 4.6 takes both modes.
            "claude-both": {
                "rules": ["anthropic-thinking-adaptive", "anthropic-thinking-budget"],
                "supports_output_config": True,
            },
        },
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_converse", "bedrock_invoke"],
        "models": {"anthropic.claude-legacy-v1:0": {"rules": ["anthropic-thinking-budget"]}},
    },
    "openai": {
        "prefix": "oa",
        "protocols": ["openai_chat", "openai_responses"],
        "models": {
            "gpt-reason": {
                "rules": ["openai-reasoning"],
                "supports_reasoning": True,
                "supports_minimal_reasoning_effort": True,
            },
            "gpt-plain": {"rules": ["openai-reasoning"]},
        },
    },
    "google": {
        "prefix": "google",
        "protocols": ["gemini"],
        "models": {
            "gemini-flash-lite": {
                "rules": ["gemini-thinking"],
                "thinking_budget": [512, 24576],
                "supports_thinking_off": True,
            },
            "gemini-pro": {"rules": ["gemini-thinking"], "thinking_budget": [128, 32768]},
        },
    },
}


@pytest.fixture(scope="session")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS, log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


def ask(content: str = "hello") -> list[dict[str, Any]]:
    return [{"role": "user", "content": content}]


def test_anthropics_sdk_gets_anthropics_words_for_a_budget(
    standing: Running,
) -> None:
    claude = anthropic.Anthropic(
        base_url=f"{standing.url}/anthropic", api_key="x", max_retries=0, timeout=15.0
    )
    try:
        with pytest.raises(anthropic.BadRequestError, match="budget_tokens"):
            claude.messages.create(
                model="claude-legacy",
                max_tokens=4096,
                thinking={"type": "enabled", "budget_tokens": 512},
                messages=ask(),
            )
        with pytest.raises(anthropic.BadRequestError) as caught:
            claude.messages.create(
                model="claude-legacy",
                max_tokens=1024,
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=ask(),
            )
        assert OVER_MAX in str(caught.value)
        assert caught.value.status_code == 400
        with pytest.raises(anthropic.BadRequestError) as caught:
            claude.messages.create(
                model="claude-legacy",
                max_tokens=4096,
                # The SDK no longer takes a `temperature` of its own, as the API refuses one:
                # it rides in the body, which is where the vendor reads it.
                extra_body={"temperature": 0.5},
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=ask(),
            )
        assert TEMPERATURE in str(caught.value)
        # A budget on the floor and under the limit, at the one temperature it allows.
        message = claude.messages.create(
            model="claude-legacy",
            max_tokens=4096,
            extra_body={"temperature": 1},
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=ask(),
        )
        assert message.stop_reason == "end_turn"
    finally:
        claude.close()
    # Each refusal is logged, with the provider that made it.
    entries = standing.requests(label="anthropic")
    assert [(entry["status"], entry["provider"]) for entry in entries] == [
        (400, "anthropic"),
        (400, "anthropic"),
        (400, "anthropic"),
        (200, "anthropic"),
    ]


def test_a_model_that_thinks_only_adaptively_refuses_a_budget(standing: Running) -> None:
    claude = anthropic.Anthropic(
        base_url=f"{standing.url}/anthropic", api_key="x", max_retries=0, timeout=15.0
    )
    try:
        with pytest.raises(anthropic.BadRequestError) as caught:
            claude.messages.create(
                model="claude-adaptive",
                max_tokens=4096,
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=ask(),
            )
        assert ENABLED_UNSUPPORTED in str(caught.value)
        with pytest.raises(anthropic.BadRequestError, match="adaptive thinking is not supported"):
            claude.messages.create(
                model="claude-legacy",
                max_tokens=4096,
                thinking={"type": "adaptive"},
                messages=ask(),
            )
        # The effort has to be a level the model takes.
        with pytest.raises(anthropic.BadRequestError) as caught:
            claude.messages.create(
                model="claude-adaptive",
                max_tokens=4096,
                output_config={"effort": "xhigh"},
                messages=ask(),
            )
        assert "output_config.effort: Input should be 'low', 'medium' or 'high'" in str(
            caught.value
        )
        assert (
            claude.messages.create(
                model="claude-adaptive",
                max_tokens=4096,
                output_config={"effort": "high"},
                messages=ask(),
            ).stop_reason
            == "end_turn"
        )
        # A model that takes no sampling parameter refuses it, thinking or not.
        with pytest.raises(anthropic.BadRequestError, match="temperature: Extra inputs"):
            claude.messages.create(
                model="claude-strict",
                max_tokens=64,
                extra_body={"temperature": 0.7},
                messages=ask(),
            )
        # And one that takes both modes takes either.
        for thinking in ({"type": "adaptive"}, {"type": "enabled", "budget_tokens": 1024}):
            assert (
                claude.messages.create(
                    model="claude-both", max_tokens=4096, thinking=thinking, messages=ask()
                ).stop_reason
                == "end_turn"
            )
    finally:
        claude.close()


def test_a_directive_still_scripts_the_answer_over_the_rules(standing: Running) -> None:
    """The packs read the request the vendor would; a directive on top still says what to
    answer, as on any model."""
    with httpx.Client(base_url=standing.url, timeout=15) as client:
        answer = client.post(
            "/anthropic/v1/messages",
            json={
                "model": "claude-legacy",
                "max_tokens": 4096,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": ask('hello [[stuntllm:{"text": "scripted", "output": 7}]]'),
            },
        )
        broken = client.post(
            "/anthropic/v1/messages",
            json={
                "model": "claude-legacy",
                "max_tokens": 1024,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                # The directive asks for a fault, and the vendor's refusal still comes first.
                "messages": ask('[[stuntllm:{"fault": "429"}]]'),
            },
        )
    assert answer.status_code == 200
    assert answer.json()["content"] == [{"type": "text", "text": "scripted"}]
    assert answer.json()["usage"]["output_tokens"] == 7
    assert broken.status_code == 400
    assert OVER_MAX in broken.text


def test_bedrock_answers_the_same_rules_through_converse_and_invoke(standing: Running) -> None:
    bedrock = boto("bedrock-runtime", f"{standing.url}/bedrock")
    model = "anthropic.claude-legacy-v1:0"
    thinking = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    try:
        calls = [
            # Converse: the budget rides in the model's own fields, the limit in the config's.
            lambda: bedrock.converse(
                modelId=model,
                messages=[{"role": "user", "content": [{"text": "hi"}]}],
                additionalModelRequestFields=thinking,
                inferenceConfig={"maxTokens": 1024},
            ),
            # InvokeModel: the Messages body as it is.
            lambda: bedrock.invoke_model(
                modelId=model,
                body=json.dumps(
                    {
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 4096,
                        "messages": ask(),
                        "thinking": {"type": "enabled", "budget_tokens": 512},
                    }
                ).encode(),
            ),
        ]
        expected = [OVER_MAX, TOO_SMALL]
        for call, words in zip(calls, expected, strict=True):
            with pytest.raises(botocore.exceptions.ClientError) as caught:
                call()
            assert caught.value.response["Error"]["Code"] == "ValidationException"
            assert caught.value.response["Error"]["Message"] == words
            assert caught.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400
        # Within the rules, both answer.
        converse = bedrock.converse(
            modelId=model,
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
            additionalModelRequestFields=thinking,
            inferenceConfig={"maxTokens": 4096},
        )
        invoke = bedrock.invoke_model(
            modelId=model,
            body=json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 4096,
                    "messages": ask(),
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                }
            ).encode(),
        )
    finally:
        bedrock.close()
    # Converse answers its own shape, and InvokeModel the Message's, read from its body.
    invoked = json.loads(invoke["body"].read())
    assert converse["stopReason"] == invoked["stop_reason"] == "end_turn"
    assert standing.requests(label="bedrock")[0]["provider"] == "bedrock"


def test_openais_sdk_gets_openais_words_for_a_reasoning_model(standing: Running) -> None:
    gpt = openai.OpenAI(base_url=f"{standing.url}/oa/v1", api_key="x", max_retries=0)
    try:
        with pytest.raises(openai.BadRequestError, match="Use 'max_completion_tokens' instead"):
            gpt.chat.completions.create(model="gpt-reason", messages=ask(), max_tokens=64)
        with pytest.raises(openai.BadRequestError) as caught:
            gpt.chat.completions.create(model="gpt-reason", messages=ask(), temperature=0.5)
        assert "Only the default (1) value is supported." in str(caught.value)
        with pytest.raises(openai.BadRequestError) as caught:
            gpt.chat.completions.create(
                model="gpt-reason", messages=ask(), reasoning_effort="xhigh"
            )
        assert "Supported values are: 'minimal', 'low', 'medium', and 'high'." in str(caught.value)
        # What the model takes: the new limit, the default sampling, an effort of its own.
        for kwargs in (
            {"max_completion_tokens": 64},
            {"temperature": 1},
            {"reasoning_effort": "minimal"},
        ):
            assert gpt.chat.completions.create(model="gpt-reason", messages=ask(), **kwargs).object
        # A model that does not reason takes the old limit and any sampling, and no effort.
        assert gpt.chat.completions.create(
            model="gpt-plain", messages=ask(), max_tokens=64, temperature=0
        ).object
        with pytest.raises(openai.BadRequestError) as caught:
            gpt.chat.completions.create(model="gpt-plain", messages=ask(), reasoning_effort="low")
        assert "Unsupported parameter: 'reasoning_effort' is not supported with this model." in str(
            caught.value
        )
    finally:
        gpt.close()


def test_the_responses_api_names_the_effort_its_own_way(standing: Running) -> None:
    gpt = openai.OpenAI(base_url=f"{standing.url}/oa/v1", api_key="x", max_retries=0)
    try:
        with pytest.raises(openai.BadRequestError) as caught:
            gpt.responses.create(model="gpt-reason", input="hi", reasoning={"effort": "xhigh"})
        assert (
            "Unsupported value: 'reasoning.effort' does not support 'xhigh' with this model."
            in str(caught.value)
        )
        with pytest.raises(openai.BadRequestError) as caught:
            gpt.responses.create(model="gpt-plain", input="hi", reasoning={"effort": "low"})
        assert "Unsupported parameter: 'reasoning.effort' is not supported with this model." in str(
            caught.value
        )
        assert gpt.responses.create(
            model="gpt-reason", input="hi", reasoning={"effort": "low"}, max_output_tokens=64
        ).status
    finally:
        gpt.close()


def test_gemini_refuses_a_budget_outside_its_range(standing: Running) -> None:
    def generate(model: str, thinking: dict[str, Any]) -> httpx.Response:
        with httpx.Client(base_url=standing.url, timeout=15) as client:
            return client.post(
                f"/google/v1beta/models/{model}:generateContent",
                json={
                    "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                    "generationConfig": {"thinkingConfig": thinking},
                },
            )

    off = generate("gemini-pro", {"thinkingBudget": 0})
    assert off.status_code == 400
    assert off.json()["error"]["status"] == "INVALID_ARGUMENT"
    assert off.json()["error"]["message"] == (
        "generationConfig.thinkingConfig.thinkingBudget: thinking cannot be turned off on this "
        "model. Use -1 for dynamic thinking, or a budget from 128 to 32768; got 0"
    )
    small = generate("gemini-flash-lite", {"thinkingBudget": 100})
    assert small.json()["error"]["message"] == (
        "generationConfig.thinkingConfig.thinkingBudget: 100 is outside the range this model "
        "takes, 512 to 24576. Use -1 for dynamic thinking, or 0 to turn thinking off"
    )
    # Dynamic, off where it can be, and inside the range; under either spelling.
    for model, thinking in (
        ("gemini-pro", {"thinkingBudget": -1}),
        ("gemini-pro", {"thinkingBudget": 128}),
        ("gemini-flash-lite", {"thinkingBudget": 0}),
        ("gemini-flash-lite", {"thinking_budget": 24576}),
    ):
        assert generate(model, thinking).status_code == 200
    assert [entry["provider"] for entry in standing.requests(label="google")] == ["google"] * 6


def test_without_a_provider_declared_no_model_is_checked() -> None:
    """The rules start only when providers are declared: every other mock answers as it did."""
    with running() as mock, httpx.Client(base_url=mock.url, timeout=15) as client:
        answer = client.post(
            "/v1/chat/completions",
            json={
                "model": "o3",
                "messages": ask(),
                "max_tokens": 64,
                "temperature": 0.2,
                "reasoning_effort": "xhigh",
            },
        )
        legacy = client.post(
            "/v1/messages",
            json={
                "model": "claude-legacy",
                "max_tokens": 16,
                "temperature": 0.2,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": ask(),
            },
        )
    assert answer.status_code == legacy.status_code == 200
