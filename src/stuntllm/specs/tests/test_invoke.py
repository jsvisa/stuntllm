"""The InvokeModel Messages body: the fields Bedrock takes for Claude, and those it refuses."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.anthropic_messages import validate_invoke

HELLO: dict[str, Any] = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "hi"}],
}


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        ({"model": "m"}, "model: Extra inputs are not permitted"),
        ({"stream": True}, "stream: Extra inputs are not permitted"),
        ({"service_tier": "auto"}, "service_tier: Extra inputs are not permitted"),
        ({"anthropic_version": "2023-06-01"}, "anthropic_version"),
    ],
)
def test_what_is_refused(extra: dict[str, Any], said: str) -> None:
    assert said in validate_invoke({**HELLO, **extra})[0]


def test_the_body_and_a_betas_fields_are_taken() -> None:
    body = {**HELLO, "anthropic_beta": ["context-1m-2025-08-07"], "context_management": {}}
    assert validate_invoke(body) == []


def test_the_version_is_required() -> None:
    body = {name: value for name, value in HELLO.items() if name != "anthropic_version"}
    assert validate_invoke(body) == ["anthropic_version: Field required"]
