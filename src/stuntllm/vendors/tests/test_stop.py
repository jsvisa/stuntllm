"""An answer with no directive that the request's own limit cut: once providers are declared,
a limit under the `[usage]` output ends the answer at the limit and says so."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running
from stuntllm.vendors.tests.test_usage import (
    BEDROCK_MODEL,
    PROVIDERS,
    USAGE,
    ask,
    claude_at,
    gpt_at,
)


def cut_to(text: str, tokens: int) -> bool:
    """Whether the text stops at `tokens` tokens of four bytes. A byte short is the same count:
    a reply that was just long enough has nothing to cut."""
    return tokens * 4 - 1 <= len(text.encode()) <= tokens * 4


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    with running(providers=PROVIDERS, usage=USAGE, log_capacity=1000) as mock:
        yield mock


@pytest.fixture
def url(standing: Running) -> Iterator[str]:
    standing.reset()
    yield standing.url
    standing.reset()


def test_a_limit_under_the_table_cuts_the_text_and_says_max_tokens(
    url: str, standing: Running
) -> None:
    with claude_at(url) as claude:
        cut = claude.messages.create(model="claude-plain", max_tokens=10, messages=ask())
        with claude.messages.stream(model="claude-plain", max_tokens=10, messages=ask()) as stream:
            final = stream.get_final_message()
    for message in (cut, final):
        assert (message.stop_reason, message.usage.output_tokens) == ("max_tokens", 10)
        assert cut_to(message.content[0].text, 40 // 4)
    assert cut.content[0].text == final.content[0].text
    entry = standing.requests(label="anthropic")[0]
    assert entry["answer"]["stop"] == "max_tokens"
    assert entry["directive"]["stop"] == "max_tokens"


@pytest.mark.parametrize("limit", [300, 301])
def test_a_limit_at_or_over_the_table_changes_nothing(url: str, limit: int) -> None:
    with claude_at(url) as claude:
        message = claude.messages.create(model="claude-plain", max_tokens=limit, messages=ask())
    assert (message.stop_reason, message.usage.output_tokens) == ("end_turn", 300)
    assert message.content[0].text.endswith(".")


def test_a_probe_of_one_token(url: str) -> None:
    with claude_at(url) as claude:
        message = claude.messages.create(model="claude-plain", max_tokens=1, messages=ask())
    assert (message.stop_reason, message.usage.output_tokens) == ("max_tokens", 1)
    assert cut_to(message.content[0].text, 4 // 4)


def test_thinking_and_text_are_cut_together(url: str) -> None:
    bedrock = boto("bedrock-runtime", f"{url}/bedrock")
    try:
        answer = bedrock.converse(
            modelId=BEDROCK_MODEL,
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
            additionalModelRequestFields={"thinking": {"type": "enabled", "budget_tokens": 1024}},
            inferenceConfig={"maxTokens": 20},
        )
    finally:
        bedrock.close()
    thinking, text = answer["output"]["message"]["content"]
    assert cut_to(thinking["reasoningContent"]["reasoningText"]["text"], 40 // 4)
    assert cut_to(text["text"], 40 // 4)
    assert (answer["stopReason"], answer["usage"]["outputTokens"]) == ("max_tokens", 20)


def test_each_protocol_says_it_under_its_own_limit(url: str) -> None:
    with gpt_at(url) as gpt:
        chat = gpt.chat.completions.create(model="gpt-plain", messages=ask(), max_tokens=10)
        response = gpt.responses.create(model="gpt-plain", input="hi", max_output_tokens=16)
        events = list(
            gpt.responses.create(model="gpt-plain", input="hi", max_output_tokens=16, stream=True)
        )
    assert (chat.choices[0].finish_reason, chat.usage.completion_tokens) == ("length", 10)
    assert cut_to(chat.choices[0].message.content, 40 // 4)
    assert (response.status, response.incomplete_details.reason) == (
        "incomplete",
        "max_output_tokens",
    )
    assert response.usage.output_tokens == 16
    assert cut_to(response.output_text, 16)
    assert events[-1].type == "response.incomplete"
    with httpx.Client(base_url=url, timeout=15) as client:
        gemini: dict[str, Any] = client.post(
            "/google/v1beta/models/gemini-flash:generateContent",
            json={
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {
                    "maxOutputTokens": 10,
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            },
        ).json()
    assert gemini["candidates"][0]["finishReason"] == "MAX_TOKENS"
    assert gemini["usageMetadata"]["candidatesTokenCount"] == 10


def test_a_scripted_answer_is_never_cut_by_the_limit(url: str) -> None:
    with claude_at(url) as claude:
        message = claude.messages.create(
            model="claude-plain",
            max_tokens=100,
            messages=ask('hi [[stuntllm:{"output": 1000}]]'),
        )
    assert (message.stop_reason, message.usage.output_tokens) == ("end_turn", 1000)


@pytest.mark.parametrize(
    "defaults",
    [{"text": "pong"}, {"output": 1000}, {"tool_calls": [{"name": "f", "input": {}}]}],
    ids=["text", "output", "tool_calls"],
)
def test_a_defaults_table_that_scripts_the_answer_is_not_cut(defaults: dict[str, Any]) -> None:
    providers = {"anthropic": PROVIDERS["anthropic"]}
    with (
        running(providers=providers, usage=USAGE, defaults=defaults) as mock,
        claude_at(mock.url) as claude,
    ):
        message = claude.messages.create(model="claude-plain", max_tokens=10, messages=ask())
    assert message.stop_reason != "max_tokens"
    if "text" not in defaults:
        assert message.content[0].text.endswith(".")


def test_a_defaults_table_of_faults_alone_keeps_the_cut() -> None:
    providers = {"anthropic": PROVIDERS["anthropic"]}
    with (
        running(providers=providers, usage=USAGE, defaults={"tag": "run"}) as mock,
        claude_at(mock.url) as claude,
    ):
        message = claude.messages.create(model="claude-plain", max_tokens=10, messages=ask())
    assert message.stop_reason == "max_tokens"


def test_a_paced_answer_is_still_cut() -> None:
    providers = {"anthropic": PROVIDERS["anthropic"]}
    defaults = {"ttft_ms": 100, "chunk_ms": 10}
    with (
        running(providers=providers, usage=USAGE, defaults=defaults) as mock,
        claude_at(mock.url) as claude,
    ):
        started = time.monotonic()
        with claude.messages.stream(model="claude-plain", max_tokens=10, messages=ask()) as stream:
            events = sum(1 for event in stream if event.type != "text")
            message = stream.get_final_message()
        took = time.monotonic() - started
    assert (message.stop_reason, message.usage.output_tokens) == ("max_tokens", 10)
    assert cut_to(message.content[0].text, 40 // 4)
    assert took >= (0.1 + 0.01 * (events - 1)) * 0.8
