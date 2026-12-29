"""Beta-gated fields end to end: a field sent without its beta is Anthropic's extra input.

The mock stands in for a gateway's upstream, so each protocol is driven as the gateway drives
it, with the beta where that protocol carries it, and the official SDK is the client.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import anthropic
import botocore.exceptions
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running
from stuntllm.vendors.rules import betas

BETA = "thinking-binding-controls-2026-08-01"
BINDING = {"prefix_mismatch_behavior": "drop_block"}
EXTRA = "thinking.adaptive.block_binding: Extra inputs are not permitted"
WRAPPED = f"The model returned the following errors: {EXTRA}"
MODEL = "anthropic.claude-opus-5-5"

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "models": {"claude-opus-5-5": {"rules": ["anthropic-thinking-adaptive"]}},
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_converse", "bedrock_invoke"],
        "models": {MODEL: {"rules": ["anthropic-thinking-adaptive"]}},
    },
}


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


def thinking(bound: bool, kind: str = "adaptive") -> dict[str, Any]:
    return {"type": kind, **({"block_binding": BINDING} if bound else {})}


# --- Anthropic Messages: the `anthropic-beta` header -------------------------------------


@pytest.fixture
def claude(standing: Running) -> Iterator[anthropic.Anthropic]:
    client = anthropic.Anthropic(
        base_url=f"{standing.url}/anthropic", api_key="x", max_retries=0, timeout=15.0
    )
    try:
        yield client
    finally:
        client.close()


def messages(claude: anthropic.Anthropic, bound: bool, header: str | None) -> Any:
    return claude.messages.create(
        model="claude-opus-5-5",
        max_tokens=4096,
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"thinking": thinking(bound)},
        extra_headers={"anthropic-beta": header} if header is not None else {},
    )


def test_messages_refuses_the_field_without_the_beta(claude: anthropic.Anthropic) -> None:
    for header in (None, "some-other-beta-2025-01-01"):
        with pytest.raises(anthropic.BadRequestError) as caught:
            messages(claude, True, header)
        assert caught.value.status_code == 400
        assert EXTRA in str(caught.value)
        assert "The model returned" not in str(caught.value)


def test_messages_takes_the_field_with_the_beta(claude: anthropic.Anthropic) -> None:
    for header in (BETA, BETA.upper(), f"client-beta-2025-01-01, {BETA}", f"a-b ,{BETA.title()}"):
        assert messages(claude, True, header).stop_reason == "end_turn"


def test_messages_takes_a_request_without_the_field(claude: anthropic.Anthropic) -> None:
    assert messages(claude, False, None).stop_reason == "end_turn"
    assert messages(claude, False, "client-beta-2025-01-01").stop_reason == "end_turn"


def test_the_path_names_the_thinking_type(claude: anthropic.Anthropic) -> None:
    with pytest.raises(anthropic.BadRequestError) as caught:
        claude.messages.create(
            model="claude-opus-5-5",
            max_tokens=64,
            messages=[{"role": "user", "content": "hi"}],
            extra_body={"thinking": {**thinking(True, "enabled"), "budget_tokens": 1024}},
        )
    assert "thinking.enabled.block_binding: Extra inputs are not permitted" in str(caught.value)


# --- Bedrock Converse: `additionalModelRequestFields.anthropic_beta` ----------------------


def converse(bedrock: Any, bound: bool, listed: list[str] | None) -> Any:
    fields: dict[str, Any] = {"thinking": thinking(bound)}
    if listed is not None:
        fields["anthropic_beta"] = listed
    return bedrock.converse(
        modelId=MODEL,
        messages=[{"role": "user", "content": [{"text": "hi"}]}],
        additionalModelRequestFields=fields,
    )


def test_converse(standing: Running) -> None:
    bedrock = boto("bedrock-runtime", f"{standing.url}/bedrock")
    try:
        for listed in (None, [], ["some-other-beta-2025-01-01"]):
            with pytest.raises(botocore.exceptions.ClientError) as caught:
                converse(bedrock, True, listed)
            assert caught.value.response["Error"]["Code"] == "ValidationException"
            assert caught.value.response["Error"]["Message"] == WRAPPED
            assert caught.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400
        assert converse(bedrock, True, [BETA])["stopReason"] == "end_turn"
        assert converse(bedrock, True, ["client-beta-2025-01-01", BETA])["stopReason"] == (
            "end_turn"
        )
        assert converse(bedrock, False, None)["stopReason"] == "end_turn"
        assert converse(bedrock, False, ["client-beta-2025-01-01"])["stopReason"] == "end_turn"
    finally:
        bedrock.close()


# --- Bedrock InvokeModel: `anthropic_beta` in the body ------------------------------------


def invoke(bedrock: Any, bound: bool, listed: list[str] | None) -> Any:
    body: dict[str, Any] = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": thinking(bound),
    }
    if listed is not None:
        body["anthropic_beta"] = listed
    return json.loads(bedrock.invoke_model(modelId=MODEL, body=json.dumps(body))["body"].read())


def test_invoke(standing: Running) -> None:
    bedrock = boto("bedrock-runtime", f"{standing.url}/bedrock")
    try:
        for listed in (None, ["some-other-beta-2025-01-01"]):
            with pytest.raises(botocore.exceptions.ClientError) as caught:
                invoke(bedrock, True, listed)
            assert caught.value.response["Error"]["Code"] == "ValidationException"
            assert caught.value.response["Error"]["Message"] == WRAPPED
            assert caught.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400
        assert invoke(bedrock, True, [BETA])["stop_reason"] == "end_turn"
        assert invoke(bedrock, True, ["client-beta-2025-01-01", BETA])["stop_reason"] == "end_turn"
        assert invoke(bedrock, False, None)["stop_reason"] == "end_turn"
    finally:
        bedrock.close()


# --- The table ----------------------------------------------------------------------------


def test_a_new_row_is_all_it_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    row = betas.GatedField(("output_config", "tier"), "tiers-2030-01-01")
    monkeypatch.setattr(betas, "GATED", (*betas.GATED, row))
    body = {"output_config": {"tier": "x"}}
    refused = betas.gated("anthropic_messages", body, ())
    assert refused == "output_config.tier: Extra inputs are not permitted"
    assert (
        betas.gated("anthropic_messages", body, (("anthropic-beta", "TIERS-2030-01-01"),)) is None
    )
    assert betas.gated("openai_chat", body, ()) is None
