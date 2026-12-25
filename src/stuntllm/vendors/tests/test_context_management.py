"""`context_management` against declared models: the beta each edit needs, and what the
answer says. The official SDKs are the clients."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running

EDITING = "context-management-2025-06-27"
COMPACTION = "compact-2026-01-12"
REFUSED = "context_management: Extra inputs are not permitted"
PACKS = {"rules": ["anthropic-thinking-adaptive"]}
BEDROCK = "anthropic.claude-opus-5-5"

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "models": {"claude-opus-5-5": PACKS, "claude-unpacked": {}},
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_invoke"],
        "models": {BEDROCK: PACKS},
    },
}

CLEAR = {
    "type": "clear_tool_uses_20250919",
    "trigger": {"type": "input_tokens", "value": 1},
    "keep": {"type": "tool_uses", "value": 0},
}
TURNS = [
    {"role": "user", "content": "go"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "x" * 400}],
    },
]


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


def post(
    standing: Running,
    model: str,
    edits: list[dict[str, Any]],
    beta: str | None = None,
    route: str = "messages",
) -> httpx.Response:
    body: dict[str, Any] = {"model": model, "messages": TURNS}
    if route == "messages":
        body["max_tokens"] = 16
    return httpx.post(
        f"{standing.url}/anthropic/v1/{route}",
        headers={"anthropic-beta": beta} if beta else {},
        json={**body, "context_management": {"edits": edits}},
    )


def test_the_field_needs_a_beta_on_an_anthropic_model(standing: Running) -> None:
    for route in ("messages", "messages/count_tokens"):
        refused = post(standing, "claude-opus-5-5", [CLEAR], route=route)
        assert refused.status_code == 400
        assert refused.json()["error"]["message"] == REFUSED
    assert post(standing, "claude-opus-5-5", [CLEAR], EDITING).status_code == 200


def test_a_model_with_no_pack_gates_nothing(standing: Running) -> None:
    answered = post(standing, "claude-unpacked", [CLEAR])
    assert answered.status_code == 200
    assert answered.json()["context_management"]["applied_edits"]


def test_each_edit_needs_its_own_beta(standing: Running) -> None:
    compact = {"type": "compact_20260112"}
    for edits, beta in (([CLEAR], COMPACTION), ([compact], EDITING)):
        refused = post(standing, "claude-opus-5-5", edits, beta)
        assert refused.status_code == 400
        assert "context_management.edits.0" in refused.json()["error"]["message"]
    assert post(standing, "claude-opus-5-5", [compact], COMPACTION).status_code == 200
    both = post(standing, "claude-opus-5-5", [CLEAR, compact], f"{EDITING},{COMPACTION}")
    assert both.status_code == 200


def test_bedrock_invoke_reads_the_beta_from_the_body(standing: Running) -> None:
    client = boto("bedrock-runtime", f"{standing.url}/bedrock")
    body: dict[str, Any] = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 16,
        "messages": TURNS,
        "context_management": {"edits": [CLEAR]},
    }
    try:
        with pytest.raises(client.exceptions.ValidationException, match=REFUSED):
            client.invoke_model(modelId=BEDROCK, body=json.dumps(body))
        answer = client.invoke_model(
            modelId=BEDROCK, body=json.dumps({**body, "anthropic_beta": [EDITING]})
        )
        applied = json.loads(answer["body"].read())["context_management"]["applied_edits"]
        assert applied[0]["cleared_tool_uses"] == 1
    finally:
        client.close()


def test_the_input_of_a_directive_wins_and_the_original_adds_what_was_cleared(
    standing: Running,
) -> None:
    def count(directive: str) -> dict[str, Any]:
        return httpx.post(
            f"{standing.url}/anthropic/v1/messages/count_tokens",
            headers={"x-stuntllm": directive},
            json={
                "model": "claude-unpacked",
                "messages": TURNS,
                "context_management": {"edits": [CLEAR]},
            },
        ).json()

    fixed = count("input=1000")
    cleared = fixed["context_management"]["original_input_tokens"] - 1000
    assert fixed["input_tokens"] == 1000
    assert cleared > 90
    counted = count("cache=auto")
    original = counted["context_management"]["original_input_tokens"]
    assert original - counted["input_tokens"] == cleared
    plain = httpx.post(
        f"{standing.url}/anthropic/v1/messages/count_tokens",
        headers={"x-stuntllm": "cache=auto"},
        json={"model": "claude-unpacked", "messages": TURNS},
    ).json()
    assert plain == {"input_tokens": original}
