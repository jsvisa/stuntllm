"""`reasoning_content` on the messages of Chat Completions: DeepSeek's models take the reasoning
of their earlier answers back (https://api-docs.deepseek.com/guides/thinking_mode), and OpenAI's
refuse the name."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from stuntllm.testing import running

UNKNOWN = "Unrecognized request argument supplied: reasoning_content"
PATH = "/aggregator/v1/chat/completions"
DEEPSEEK = (
    "deepseek-chat",
    "deepseek-reasoner",
    "deepseek-flash",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
)

OVERLAID: dict[str, Any] = {
    "aggregator": {
        "unknown_models": "answer",
        "models": {
            "deepseek-v4-pro": {},
            "own-model": {"aliases": ["own-alias"], "supports_reasoning_content": True},
        },
    }
}
"""A file's tables over the preset's: one of its models with an empty table, and one more."""


def talk(role: str = "assistant", **extra: Any) -> list[dict[str, Any]]:
    """A conversation whose middle message carries the extra fields."""
    return [
        {"role": "user", "content": "hi"},
        {"role": role, "content": "yo", **extra},
        {"role": "user", "content": "again"},
    ]


@pytest.fixture(scope="module")
def client() -> Iterator[httpx.Client]:
    mock = running(preset="vendors", providers=OVERLAID)
    try:
        with httpx.Client(base_url=mock.url, timeout=15) as http:
            yield http
    finally:
        mock.stop()


def send(client: httpx.Client, model: str, messages: list[Any], **extra: Any) -> httpx.Response:
    return client.post(PATH, json={"model": model, "messages": messages, **extra})


@pytest.mark.parametrize("model", [*DEEPSEEK, "own-model", "own-alias"])
@pytest.mark.parametrize("reasoning", ["thought", "", None])
def test_a_model_with_the_flag_takes_it(
    client: httpx.Client, model: str, reasoning: str | None
) -> None:
    messages = talk(reasoning_content=reasoning)
    assert send(client, model, messages).status_code == 200
    assert send(client, model, messages, stream=True).status_code == 200


@pytest.mark.parametrize("model", ["gpt-5", "o3", "claude-sonnet-4-6", "not-listed"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_a_model_without_the_flag_refuses_it(
    client: httpx.Client, model: str, stream: bool
) -> None:
    refused = send(client, model, talk(reasoning_content="thought"), stream=stream)
    assert refused.status_code == 400
    assert refused.json()["error"]["message"] == UNKNOWN


def test_without_providers_it_is_refused(http: httpx.Client) -> None:
    refused = http.post(
        "/v1/chat/completions",
        json={"model": "deepseek-v4-pro", "messages": talk(reasoning_content="thought")},
    )
    assert refused.status_code == 400
    assert refused.json()["error"]["message"] == UNKNOWN


@pytest.mark.parametrize("model", ["deepseek-v4-pro", "gpt-5", "not-listed"])
def test_a_request_without_it_is_answered_as_before(client: httpx.Client, model: str) -> None:
    assert send(client, model, talk()).status_code == 200


@pytest.mark.parametrize("role", ["user", "system"])
def test_only_an_assistant_message_carries_it(client: httpx.Client, role: str) -> None:
    refused = send(client, "deepseek-v4-pro", talk(role, reasoning_content="thought"))
    assert refused.status_code == 400
    assert refused.json()["error"]["message"] == UNKNOWN


@pytest.mark.parametrize(
    ("messages", "problem"),
    [
        (
            talk(reasoning_content=7),
            "$.messages[1].reasoning_content: expected str, got int",
        ),
        (
            talk(reasoning_content="thought", invented=1),
            "Unrecognized request argument supplied: invented",
        ),
    ],
    ids=["a wrong type", "another unknown name"],
)
def test_the_rest_of_the_schema_still_holds(
    client: httpx.Client, messages: list[Any], problem: str
) -> None:
    refused = send(client, "deepseek-v4-pro", messages)
    assert refused.status_code == 400
    assert refused.json()["error"]["message"] == problem
