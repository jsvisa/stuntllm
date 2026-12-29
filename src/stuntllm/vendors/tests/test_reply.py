"""The reply's text with no directive, once providers are declared: about as long as its
output, the same for the same request, and carried each protocol's own way.

A two-letter `ok` would keep every later prompt of a session short, so the input, the prompt
cache and the cost of a long session would look nothing like a real one. The text is made from
the request instead, four bytes a token as the input is counted.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import openai
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running
from stuntllm.vendors.tests.test_usage import PROVIDERS, USAGE, ask, claude_at, gpt_at

DEEPSEEK = {
    "deepseek": {
        "prefix": "ds",
        "protocols": ["openai_compatible"],
        "models": {"deepseek-reasoner": {}, "deepseek-chat": {}},
    }
}
SLACK = 30
"""How far past its length a reply may run: its last sentence is finished, in a few words."""


def within(text: str, tokens: int) -> bool:
    """Whether the text is about `tokens` tokens, at four bytes a token."""
    return tokens * 4 - 1 <= len(text.encode()) <= tokens * 4 + SLACK


@pytest.fixture(scope="session")
def standing() -> Iterator[Running]:
    mock = running(providers={**PROVIDERS, **DEEPSEEK}, usage=USAGE, log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def url(standing: Running) -> Iterator[str]:
    standing.reset()
    yield standing.url
    standing.reset()


def text_of(message: Any) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def thinking_of(message: Any) -> str:
    return "".join(block.thinking for block in message.content if block.type == "thinking")


def reasoning_content_of(message: Any) -> Any:
    """DeepSeek's `reasoning_content`, which the OpenAI SDK keeps as a field of its own."""
    return message.model_extra.get("reasoning_content")


def test_the_text_is_about_as_long_as_the_output_and_the_same_every_time(url: str) -> None:
    claude = claude_at(url)
    try:
        first = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        again = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        other = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask("bye"))
        whole = claude.messages.create(model="claude-plain", max_tokens=4096, messages=ask())
    finally:
        claude.close()
    # About as long as the output, and that is what the usage says the output is.
    assert within(text_of(first), first.usage.output_tokens)
    assert within(text_of(whole), whole.usage.output_tokens)
    # Made from the request: the same request gets the same text, and no other does.
    assert text_of(first) == text_of(again)
    assert text_of(first) != text_of(other)
    # Plain prose: sentences that end, and no marker of the mock's own in what a client sends back.
    assert text_of(whole).endswith(".")
    assert "stuntllm" not in text_of(first)


def test_a_thinking_model_answers_a_thinking_block_as_long_as_the_reasoning(
    url: str, standing: Running
) -> None:
    claude = claude_at(url)
    try:
        on = claude.messages.create(
            model="claude-legacy",
            max_tokens=4096,
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=ask(),
        )
        off = claude.messages.create(model="claude-legacy", max_tokens=4096, messages=ask())
    finally:
        claude.close()
    assert [block.type for block in on.content] == ["thinking", "text"]
    assert on.usage.output_tokens == 150
    assert within(thinking_of(on), 75)
    assert within(text_of(on), 75)
    assert thinking_of(on) != text_of(on)
    # Thinking off: no thinking block, and the whole output is text.
    assert [block.type for block in off.content] == ["text"]
    assert within(text_of(off), 150)
    # The log keeps what was sent, where it keeps a directive.
    entry = standing.requests(label="anthropic")[0]
    assert (entry["directive"]["thinking"], entry["directive"]["text"]) == (
        thinking_of(on),
        text_of(on),
    )
    assert entry["channel"] is None


def test_a_stream_delivers_the_same_text_in_deltas(url: str) -> None:
    claude = claude_at(url)
    try:
        whole = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        with claude.messages.stream(model="claude-plain", max_tokens=64, messages=ask()) as stream:
            deltas = list(stream.text_stream)
            final = stream.get_final_message()
    finally:
        claude.close()
    assert len(deltas) > 1
    assert "".join(deltas) == text_of(final) == text_of(whole)


def test_a_session_grows_as_the_answers_come_back(url: str) -> None:
    """In a session the client sends the earlier answers back, and the prompt grows by them."""
    claude = claude_at(url)
    history: list[dict[str, Any]] = ask()
    try:
        first = claude.messages.create(model="claude-plain", max_tokens=4096, messages=history)
        history += [
            {"role": "assistant", "content": first.content[0].text},
            {"role": "user", "content": "and now?"},
        ]
        second = claude.messages.create(model="claude-plain", max_tokens=4096, messages=history)
    finally:
        claude.close()
    assert second.usage.input_tokens > first.usage.input_tokens + 200
    assert text_of(second) != text_of(first)


def test_chat_completions_reports_the_reasoning_and_shows_none_of_it(url: str) -> None:
    gpt = gpt_at(url)
    deepseek = openai.OpenAI(base_url=f"{url}/ds/deepseek", api_key="x", max_retries=0)
    try:
        answer = gpt.chat.completions.create(model="gpt-reason", messages=ask()).choices[0].message
        plain = gpt.chat.completions.create(model="gpt-plain", messages=ask()).choices[0].message
        reasoner = (
            deepseek.chat.completions.create(model="deepseek-reasoner", messages=ask())
            .choices[0]
            .message
        )
        chatter = (
            deepseek.chat.completions.create(model="deepseek-chat", messages=ask())
            .choices[0]
            .message
        )
    finally:
        gpt.close()
        deepseek.close()
    # Chat Completions has nowhere to put reasoning text: the share of it is missing from the text.
    assert within(answer.content, 100)
    assert within(plain.content, 200)
    # A provider that reports it, as DeepSeek does, shows it in its own field.
    assert within(reasoning_content_of(reasoner), 100)
    assert within(reasoner.content, 100)
    assert reasoning_content_of(chatter) is None
    assert within(chatter.content, 200)


def test_responses_puts_the_reasoning_in_its_summary_only_when_asked(url: str) -> None:
    gpt = gpt_at(url)
    try:
        asked = gpt.responses.create(
            model="gpt-reason", input="hi", reasoning={"effort": "low", "summary": "auto"}
        )
        unasked = gpt.responses.create(model="gpt-reason", input="hi", reasoning={"effort": "low"})
        plain = gpt.responses.create(model="gpt-plain", input="hi")
    finally:
        gpt.close()
    kinds = [item.type for item in asked.output]
    assert kinds == ["reasoning", "message"]
    assert within(asked.output[0].summary[0].text, 100)  # type: ignore[union-attr,index]
    assert within(asked.output_text, 100)
    # Not asked: the reasoning is counted and nothing of it is shown.
    assert unasked.output[0].summary == []  # type: ignore[union-attr]
    assert unasked.usage.output_tokens_details.reasoning_tokens == 100
    assert [item.type for item in plain.output] == ["message"]
    assert within(plain.output_text, 200)


def test_gemini_shows_its_thoughts_only_when_asked_and_bedrock_its_reasoning(url: str) -> None:
    def generate(thinking: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(base_url=url, timeout=15) as client:
            return client.post(
                "/google/v1beta/models/gemini-pro:generateContent",
                json={
                    "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                    "generationConfig": {"thinkingConfig": thinking},
                },
            ).json()

    shown = generate({"thinkingBudget": -1, "includeThoughts": True})
    hidden = generate({"thinkingBudget": -1})
    parts = shown["candidates"][0]["content"]["parts"]
    thought = "".join(part["text"] for part in parts if part.get("thought"))
    answer = "".join(part["text"] for part in parts if not part.get("thought"))
    assert within(thought, 100)
    assert within(answer, 100)
    assert all("thought" not in part for part in hidden["candidates"][0]["content"]["parts"])
    assert within(
        "".join(part["text"] for part in hidden["candidates"][0]["content"]["parts"]), 100
    )

    bedrock = boto("bedrock-runtime", f"{url}/bedrock")
    try:
        converse = bedrock.converse(
            modelId="anthropic.claude-legacy-v1:0",
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
            additionalModelRequestFields={"thinking": {"type": "enabled", "budget_tokens": 1024}},
            inferenceConfig={"maxTokens": 4096},
        )
    finally:
        bedrock.close()
    content = converse["output"]["message"]["content"]
    assert [next(iter(block)) for block in content] == ["reasoningContent", "text"]
    assert within(content[0]["reasoningContent"]["reasoningText"]["text"], 100)
    assert within(content[1]["text"], 100)


def test_a_directive_s_text_and_a_defaults_text_still_win(url: str) -> None:
    claude = claude_at(url)
    try:
        own = claude.messages.create(
            model="claude-plain",
            max_tokens=64,
            messages=ask('hi [[stuntllm:{"text": "own", "output": 3}]]'),
        )
    finally:
        claude.close()
    assert (text_of(own), own.usage.output_tokens) == ("own", 3)
    with running(
        providers={"anthropic": PROVIDERS["anthropic"]}, usage=USAGE, defaults={"text": "pong"}
    ) as mock:
        claude = claude_at(mock.url)
        try:
            defaulted = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        finally:
            claude.close()
    # The table's text, and the usage still counted around it.
    assert (text_of(defaulted), defaulted.usage.output_tokens) == ("pong", 64)


def test_output_that_is_all_reasoning_leaves_no_text() -> None:
    providers = {"anthropic": PROVIDERS["anthropic"]}
    usage = {"output": 200, "reasoning_share": 1.0}
    with running(providers=providers, usage=usage) as mock:
        claude = claude_at(mock.url)
        try:
            message = claude.messages.create(
                model="claude-legacy",
                max_tokens=4096,
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=ask(),
            )
        finally:
            claude.close()
    assert [block.type for block in message.content] == ["thinking"]
    assert within(thinking_of(message), 150)
    assert message.stop_reason == "end_turn"


def test_with_no_provider_declared_the_text_stays_ok() -> None:
    with running() as mock:
        claude = claude_at(mock.url)
        try:
            message = claude.messages.create(model="claude-plain", max_tokens=4096, messages=ask())
        finally:
            claude.close()
    assert text_of(message) == "ok"


def test_a_defaults_blocks_list_replaces_the_stand_in_s_whole_content() -> None:
    blocks = [{"type": "text", "text": "pong"}]
    with running(
        providers={"anthropic": PROVIDERS["anthropic"]}, usage=USAGE, defaults={"blocks": blocks}
    ) as mock:
        claude = claude_at(mock.url)
        try:
            answer = claude.messages.create(
                model="claude-plain",
                max_tokens=64,
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=ask(),
            )
        finally:
            claude.close()
    assert [block.type for block in answer.content] == ["text"]
    assert (text_of(answer), answer.usage.output_tokens) == ("pong", 64)
