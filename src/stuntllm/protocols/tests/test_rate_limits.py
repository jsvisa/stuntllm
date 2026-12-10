"""The rate-limit headers of each protocol say what the test set, under the provider's names."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

LIMITS = {"rate_limits": {"requests": {"remaining": "3", "reset": "7s"}, "tokens": {"limit": 100}}}

SET = {"3", "7s", "100"}
"""The values the directive sets, as the headers carry them."""


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


Body = Callable[[dict[str, Any]], dict[str, Any]]


def anthropic(extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "claude-test",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": f"hello {marker(**extra)}"}],
    }


def chat(extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "gpt-test",
        "messages": [{"role": "user", "content": f"hello {marker(**extra)}"}],
    }


def responses(extra: dict[str, Any]) -> dict[str, Any]:
    return {"model": "gpt-test", "input": f"hello {marker(**extra)}"}


ANTHROPIC = {
    "anthropic-ratelimit-requests-remaining": "3",
    "anthropic-ratelimit-tokens-limit": "100",
    "anthropic-ratelimit-requests-limit": "1000",
}
"""Anthropic reports no reset time, so the test's `reset` has no header to go in."""
OPENAI = {
    "x-ratelimit-remaining-requests": "3",
    "x-ratelimit-reset-requests": "7s",
    "x-ratelimit-limit-tokens": "100",
    "x-ratelimit-limit-requests": "5000",
}
"""What each provider's headers say: the set values it has a header for, and one placeholder."""

CASES: list[tuple[str, Body, dict[str, str]]] = [
    ("/v1/messages", anthropic, ANTHROPIC),
    ("/v1/chat/completions", chat, OPENAI),
    ("/v1/responses", responses, OPENAI),
]


@pytest.mark.parametrize(("path", "body_of", "expected"), CASES)
def test_an_answer_carries_the_set_values(
    http: httpx.Client, path: str, body_of: Body, expected: dict[str, str]
) -> None:
    response = http.post(path, json=body_of(LIMITS))
    assert response.status_code == 200
    for name, value in expected.items():
        assert response.headers[name] == value


@pytest.mark.parametrize(("path", "body_of", "expected"), CASES)
def test_a_rate_limit_error_carries_the_set_values(
    http: httpx.Client, path: str, body_of: Body, expected: dict[str, str]
) -> None:
    """On a 429 a provider zeroes what is left, and what the test set is what it says is left."""
    response = http.post(path, json=body_of({**LIMITS, "fault": "429", "retry_after": 0}))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "0"
    for name, value in expected.items():
        assert response.headers[name] == value
    # A count the test did not set keeps the 429's own: nothing is left of it.
    left = [name for name in response.headers if "remaining" in name and name not in expected]
    assert left
    assert all(response.headers[name] == "0" for name in left)


@pytest.mark.parametrize(("path", "body_of", "expected"), CASES)
def test_without_a_directive_the_placeholders_stay(
    http: httpx.Client, path: str, body_of: Body, expected: dict[str, str]
) -> None:
    response = http.post(path, json=body_of({}))
    assert response.status_code == 200
    for name in expected:
        assert response.headers[name] not in SET


def test_bedrock_reports_no_rate_limits_so_nothing_is_set(
    http: httpx.Client, signed: dict[str, str]
) -> None:
    body = {
        "max_tokens": 16,
        "messages": [{"role": "user", "content": f"hello {marker(**LIMITS)}"}],
    }
    response = http.post("/model/test/invoke", json=body, headers=signed)
    assert response.status_code == 200
    assert not [name for name in response.headers if "ratelimit" in name]
