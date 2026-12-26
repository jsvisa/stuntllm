"""`accept_vendor_signatures`: a conversation recorded from the real API is replayed with the
thinking blocks its vendor signed, and the mock's own signatures stay strict."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from stuntllm.core import signatures
from stuntllm.testing import Running, running
from stuntllm.vendors.models import Model
from stuntllm.vendors.rules import refusal

ASK = {"role": "user", "content": "hi"}
FORGED = "messages.1.content.0: Invalid `signature` in `thinking` block"
VENDOR = base64.b64encode(b"\x12\xa4\x01what only the vendor can read").decode()
PROVIDERS = {
    "claude": {
        "prefix": "claude",
        "protocols": ["anthropic_messages"],
        "models": {
            "signing": {"rules": ["anthropic-signatures"]},
            "thinking": {"rules": ["anthropic-thinking-budget"]},
        },
    }
}


@pytest.fixture(scope="module")
def replaying() -> Iterator[Running]:
    mock = running(providers=PROVIDERS, accept_vendor_signatures=True)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture(scope="module")
def strict() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


def ask(mock: Running, signature: str, model: str = "signing") -> httpx.Response:
    block = {"type": "thinking", "thinking": "pondering", "signature": signature}
    messages = [ASK, {"role": "assistant", "content": [block]}, ASK]
    body = {"model": model, "max_tokens": 64, "messages": messages}
    return httpx.post(f"{mock.url}/claude/v1/messages", json=body, timeout=15)


@pytest.mark.parametrize("model", ["signing", "thinking"])
def test_a_vendors_signature_is_taken_only_with_the_switch(
    replaying: Running, strict: Running, model: str
) -> None:
    assert ask(replaying, VENDOR, model).status_code == 200
    refused = ask(strict, VENDOR, model)
    assert refused.status_code == 400
    assert refused.json()["error"]["message"] == FORGED


@pytest.mark.parametrize(
    "signature",
    ["", "not a signature", VENDOR[:-1], f"{VENDOR}é", "stuntllm1.forged", "stuntllm1.e30.AAAA"],
)
def test_the_switch_still_refuses_what_is_no_signature(replaying: Running, signature: str) -> None:
    refused = ask(replaying, signature)
    assert refused.status_code == 400
    assert refused.json()["error"]["message"] == FORGED


def test_the_mocks_own_signature_still_binds_the_conversation(replaying: Running) -> None:
    here = signatures.prefix_of("anthropic_messages", {"messages": [ASK]})
    elsewhere = signatures.prefix_of("anthropic_messages", {"messages": []})

    assert ask(replaying, signatures.sign("pondering", here)).status_code == 200
    refused = ask(replaying, signatures.sign("pondering", elsewhere))
    assert refused.status_code == 400
    assert "bound to a different conversation" in refused.json()["error"]["message"]


def test_converses_reasoning_is_taken_too() -> None:
    block = {"reasoningContent": {"reasoningText": {"text": "x", "signature": VENDOR}}}
    body: dict[str, Any] = {"messages": [ASK, {"role": "assistant", "content": [block]}, ASK]}
    model = Model("claude", rules=("anthropic-signatures",))

    assert refusal("bedrock_converse", body, model, vendor_signatures=True) is None
    assert FORGED in str(refusal("bedrock_converse", body, model))
