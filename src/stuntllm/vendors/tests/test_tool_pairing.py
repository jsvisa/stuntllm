"""Chat Completions' tool pairing, held for OpenAI's own models, and the signature check as a
pack of its own."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from stuntllm.core import signatures
from stuntllm.testing import Running, running
from stuntllm.vendors.models import Model
from stuntllm.vendors.rules import refusal

MISSING = (
    "An assistant message with 'tool_calls' must be followed by tool messages responding to "
    "each 'tool_call_id'. The following tool_call_ids did not have response messages: {ids}"
)
ORPHAN = (
    "Invalid parameter: messages with role 'tool' must be a response to a preceeding message "
    "with 'tool_calls'."
)
OTHER = "Invalid parameter: 'tool_call_id' of 'z' not found in 'tool_calls' of previous message."

ASK = {"role": "user", "content": "go"}
SYSTEM = {"role": "system", "content": "be brief"}


def calls(*ids: str) -> dict[str, Any]:
    function = {"name": "f", "arguments": "{}"}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": i, "type": "function", "function": function} for i in ids],
    }


def answer(identifier: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": identifier, "content": "1"}


TAKEN = {
    "one call": [ASK, calls("a"), answer("a")],
    "parallel": [ASK, calls("a", "b"), answer("b"), answer("a"), ASK],
    "a system message between": [ASK, calls("a"), SYSTEM, answer("a")],
    "a legacy function result": [
        ASK,
        {"role": "assistant", "content": None, "function_call": {"name": "f", "arguments": ""}},
        {"role": "function", "name": "f", "content": "1"},
    ],
}

REFUSED = {
    "no result": ([ASK, calls("a"), ASK], MISSING.format(ids="a")),
    "one of two": ([ASK, calls("a", "b"), answer("a")], MISSING.format(ids="b")),
    "trailing calls": ([ASK, calls("a", "b")], MISSING.format(ids="a, b")),
    "no call": ([ASK, answer("a")], ORPHAN),
    "after the turn": ([ASK, calls("a"), answer("a"), ASK, answer("a")], ORPHAN),
    "another id": ([ASK, calls("a"), answer("z")], OTHER),
}

OPENAI = Model("gpt-5", rules=("openai-reasoning",), flags={"supports_reasoning": True})
OTHERS = Model("deepseek-chat")


@pytest.mark.parametrize("protocol", ["openai_chat", "azure_openai"])
@pytest.mark.parametrize("messages", TAKEN.values(), ids=TAKEN.keys())
def test_an_openai_model_takes(protocol: str, messages: list[Any]) -> None:
    assert refusal(protocol, {"messages": messages}, OPENAI) is None


@pytest.mark.parametrize("protocol", ["openai_chat", "azure_openai"])
@pytest.mark.parametrize(("messages", "problem"), REFUSED.values(), ids=REFUSED.keys())
def test_an_openai_model_refuses(protocol: str, messages: list[Any], problem: str) -> None:
    assert refusal(protocol, {"messages": messages}, OPENAI) == problem


@pytest.mark.parametrize(("messages", "problem"), REFUSED.values(), ids=REFUSED.keys())
def test_a_compatible_model_is_not_held_to_it(messages: list[Any], problem: str) -> None:
    assert refusal("openai_chat", {"messages": messages}, OTHERS) is None


FORGED = "messages.1.content.0: Invalid `signature` in `thinking` block"
PROVIDERS = {
    "claude": {
        "prefix": "claude",
        "protocols": ["anthropic_messages"],
        "models": {"signing": {"rules": ["anthropic-signatures"]}},
    }
}


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


def ask(standing: Running, signature: str, **extra: Any) -> httpx.Response:
    block = {"type": "thinking", "thinking": "pondering", "signature": signature}
    body = {
        "model": "signing",
        "max_tokens": 64,
        "messages": [ASK, {"role": "assistant", "content": [block]}, ASK],
        **extra,
    }
    return httpx.post(f"{standing.url}/claude/v1/messages", json=body, timeout=15)


def test_the_signature_pack_alone_checks_signatures(standing: Running) -> None:
    response = ask(standing, "forged")

    assert response.status_code == 400
    assert response.json()["error"]["message"] == FORGED


def test_the_signature_pack_alone_takes_a_signature_the_mock_made(standing: Running) -> None:
    prefix = signatures.prefix_of("anthropic_messages", {"messages": [ASK]})

    assert ask(standing, signatures.sign("pondering", prefix)).status_code == 200


def test_the_signature_pack_alone_brings_no_thinking_rule_and_no_beta_gate(
    standing: Running,
) -> None:
    prefix = signatures.prefix_of("anthropic_messages", {"messages": [ASK]})
    thinking = {
        "type": "enabled",
        "budget_tokens": 1,
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }

    response = ask(standing, signatures.sign("pondering", prefix), thinking=thinking)

    assert response.status_code == 200
