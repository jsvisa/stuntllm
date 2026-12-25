"""Mid-conversation system messages against declared models: who takes them, and behind
which beta a field of theirs is read. The official SDKs are the clients."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import anthropic
import httpx
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running

CLEAR_AT = "mid-conversation-system-clear-at-2026-08-21"
EFFORT_BETA = "mid-conversation-output-config-2026-07-01"
UNSUPPORTED = "role 'system' is not supported on this model"
PACKS = {"rules": ["anthropic-thinking-adaptive"]}
REFUSING = {"supports_mid_conversation_system": False}
BEDROCK = "anthropic.claude-opus-5-5"

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "models": {
            "claude-opus-5-5": {**PACKS, "supports_mid_conversation_system": True},
            "claude-unflagged": PACKS,
            "claude-old": {**PACKS, **REFUSING},
            "claude-old-unpacked": REFUSING,
        },
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_invoke"],
        "models": {BEDROCK: PACKS, "anthropic.claude-old": REFUSING},
    },
}

TURNS = [{"role": "user", "content": "hi"}, {"role": "system", "content": "be brief"}]
SCOPED = [TURNS[0], {**TURNS[1], "clear_at": "next_user_message"}]
EFFORT = [TURNS[0], {"role": "system", "content": [], "output_config": {"effort": "low"}}]


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


def post(standing: Running, model: str, turns: Any, beta: str | None = None) -> httpx.Response:
    return httpx.post(
        f"{standing.url}/anthropic/v1/messages",
        headers={"anthropic-beta": beta} if beta else {},
        json={"model": model, "max_tokens": 16, "messages": turns},
    )


def message_of(answer: httpx.Response) -> str:
    assert answer.status_code == 400
    return str(answer.json()["error"]["message"])


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-unflagged"])
def test_a_model_takes_it_unless_it_says_it_does_not(standing: Running, model: str) -> None:
    assert post(standing, model, TURNS).status_code == 200


@pytest.mark.parametrize("model", ["claude-old", "claude-old-unpacked"])
def test_a_model_that_says_no(standing: Running, model: str) -> None:
    assert message_of(post(standing, model, TURNS)) == UNSUPPORTED
    assert post(standing, model, TURNS[:1]).status_code == 200


def test_count_tokens_is_held_to_the_model_too(standing: Running) -> None:
    client = anthropic.Anthropic(
        base_url=f"{standing.url}/anthropic", api_key="x", max_retries=0, timeout=15.0
    )
    with client, pytest.raises(anthropic.BadRequestError) as caught:
        client.messages.count_tokens(model="claude-old", messages=TURNS)  # type: ignore[arg-type]
    assert UNSUPPORTED in str(caught.value)


@pytest.mark.parametrize(
    ("turns", "beta", "field"),
    [(SCOPED, CLEAR_AT, "messages.1.clear_at"), (EFFORT, EFFORT_BETA, "messages.1.output_config")],
)
def test_a_field_is_read_only_under_its_beta(
    standing: Running, turns: Any, beta: str, field: str
) -> None:
    for header in (None, "some-other-beta-2025-01-01"):
        answer = post(standing, "claude-opus-5-5", turns, header)
        assert message_of(answer) == f"{field}: Extra inputs are not permitted"
    assert post(standing, "claude-opus-5-5", turns, f"a-b-2025-01-01,{beta}").status_code == 200


def test_invoke_model(standing: Running) -> None:
    bedrock = boto("bedrock-runtime", f"{standing.url}/bedrock")

    def invoke(model: str, turns: Any, betas: list[str] | None = None) -> Any:
        body: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 16,
            "messages": turns,
        }
        if betas:
            body["anthropic_beta"] = betas
        return bedrock.invoke_model(modelId=model, body=json.dumps(body))

    try:
        assert invoke(BEDROCK, TURNS)["ResponseMetadata"]["HTTPStatusCode"] == 200
        assert invoke(BEDROCK, SCOPED, [CLEAR_AT])["ResponseMetadata"]["HTTPStatusCode"] == 200
        with pytest.raises(bedrock.exceptions.ValidationException) as caught:
            invoke(BEDROCK, SCOPED)
        assert "messages.1.clear_at: Extra inputs" in str(caught.value)
        with pytest.raises(bedrock.exceptions.ValidationException) as caught:
            invoke("anthropic.claude-old", TURNS)
        assert UNSUPPORTED in str(caught.value)
    finally:
        bedrock.close()
