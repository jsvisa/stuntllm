"""Usage with no directive, once providers are declared: counted from what the request says.

Real traffic carries no directive, so the mock counts the usage the way a vendor would: the
input from the prompt, the output under the request's own limit, and a share of it reasoning
when the request turned thinking on. Each provider's official SDK is the client, and a count is
right when it is what the SDK reports, and the same every time.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import anthropic
import httpx
import openai
import pytest

from stuntllm.conftest import boto
from stuntllm.testing import Running, running

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "usage": {"output": 300},
        "models": {
            # A model with a table of its own, and one that keeps its provider's.
            "claude-legacy": {"rules": ["anthropic-thinking-budget"], "usage": {"output": 150}},
            "claude-plain": {},
        },
    },
    "openai": {
        "prefix": "oa",
        "protocols": ["openai_chat", "openai_responses", "openai_embeddings"],
        "models": {
            "gpt-reason": {
                "rules": ["openai-reasoning"],
                "supports_reasoning": True,
                "supports_none_reasoning_effort": True,
            },
            "gpt-plain": {"rules": ["openai-reasoning"]},
        },
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_converse", "bedrock_invoke"],
        "models": {"anthropic.claude-legacy-v1:0": {}},
    },
    "google": {
        "prefix": "google",
        "protocols": ["gemini"],
        "models": {
            "gemini-pro": {
                "rules": ["gemini-thinking"],
                "supports_reasoning": True,
                "thinking_budget": [128, 32768],
            },
            # One whose thinking can be turned off.
            "gemini-flash": {
                "rules": ["gemini-thinking"],
                "supports_reasoning": True,
                "thinking_budget": [0, 24576],
            },
        },
    },
}
USAGE = {"output": 200, "reasoning_share": 0.5}
"""The file's own `[usage]` table: what a model under no other table is answered with."""

BEDROCK_MODEL = "anthropic.claude-legacy-v1:0"
BIG_SYSTEM = "You are a careful assistant. " * 200
"""Long enough to be a cache breakpoint's 1,024 tokens: 5,200 bytes, 1,300 of them."""


@pytest.fixture(scope="session")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS, usage=USAGE, log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def url(standing: Running) -> Iterator[str]:
    standing.reset()
    yield standing.url
    standing.reset()


def ask(content: str = "hello") -> list[dict[str, Any]]:
    return [{"role": "user", "content": content}]


def claude_at(url: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        base_url=f"{url}/anthropic", api_key="x", max_retries=0, timeout=15.0
    )


def gpt_at(url: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{url}/oa/v1", api_key="x", max_retries=0, timeout=15.0)


def test_the_input_is_counted_from_the_prompt_and_a_count_agrees(url: str) -> None:
    claude = claude_at(url)
    try:
        message = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        counted = claude.messages.count_tokens(model="claude-plain", messages=ask())
        longer = claude.messages.create(
            model="claude-plain", max_tokens=64, messages=ask("hello " * 200)
        )
        # What `cache: "auto"` counts is what the stand-in counts. The directive rides on a
        # header, so the prompt is the same one and not a letter longer.
        auto = claude.messages.create(
            model="claude-plain",
            max_tokens=64,
            messages=ask(),
            extra_headers={"x-stuntllm": "cache=auto"},
        )
    finally:
        claude.close()
    whole = message.usage.input_tokens
    assert whole > 10
    assert whole == counted.input_tokens == auto.usage.input_tokens
    assert longer.usage.input_tokens > whole
    # Nothing was read from or written to a cache the request did not mark.
    assert (message.usage.cache_read_input_tokens, message.usage.cache_creation_input_tokens) == (
        0,
        0,
    )


def test_the_output_is_the_least_of_the_limit_and_the_table(url: str) -> None:
    claude = claude_at(url)
    try:
        short = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        whole = claude.messages.create(model="claude-plain", max_tokens=4096, messages=ask())
        # The model's table, under the provider's, under the file's.
        own = claude.messages.create(model="claude-legacy", max_tokens=4096, messages=ask())
    finally:
        claude.close()
    assert short.usage.output_tokens == 64
    assert whole.usage.output_tokens == 300
    assert own.usage.output_tokens == 150


def test_each_protocol_reads_the_limit_by_its_own_name(url: str) -> None:
    gpt = gpt_at(url)
    bedrock = boto("bedrock-runtime", f"{url}/bedrock")
    try:
        assert (
            gpt.chat.completions.create(
                model="gpt-plain", messages=ask(), max_tokens=64
            ).usage.completion_tokens
            == 64
        )
        assert (
            gpt.chat.completions.create(
                model="gpt-plain", messages=ask(), max_completion_tokens=64
            ).usage.completion_tokens
            == 64
        )
        assert (
            gpt.chat.completions.create(model="gpt-plain", messages=ask()).usage.completion_tokens
            == 200
        )
        assert (
            gpt.responses.create(
                model="gpt-plain", input="hi", max_output_tokens=64
            ).usage.output_tokens
            == 64
        )
        assert gpt.responses.create(model="gpt-plain", input="hi").usage.output_tokens == 200
        converse = bedrock.converse(
            modelId=BEDROCK_MODEL,
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
            inferenceConfig={"maxTokens": 64},
        )
        invoke = bedrock.invoke_model(
            modelId=BEDROCK_MODEL,
            body=json.dumps(
                {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 64, "messages": ask()}
            ).encode(),
        )
    finally:
        gpt.close()
        bedrock.close()
    assert converse["usage"]["outputTokens"] == 64
    assert json.loads(invoke["body"].read())["usage"]["output_tokens"] == 64
    with httpx.Client(base_url=url, timeout=15) as client:
        answer = client.post(
            "/google/v1beta/models/gemini-flash:generateContent",
            json={
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {
                    "maxOutputTokens": 64,
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            },
        ).json()["usageMetadata"]
    # Gemini keeps thinking and the rest of the output apart; with thinking off, all 64 are text.
    assert (answer["candidatesTokenCount"], answer.get("thoughtsTokenCount")) == (64, None)


def test_reasoning_is_a_share_of_the_output_when_the_request_turns_thinking_on(url: str) -> None:
    gpt = gpt_at(url)
    claude = claude_at(url)
    try:
        reasoning = gpt.chat.completions.create(
            model="gpt-reason", messages=ask(), max_completion_tokens=64
        ).usage
        # A reasoning model thinks unless the effort says not to.
        none = gpt.chat.completions.create(
            model="gpt-reason", messages=ask(), reasoning_effort="none"
        ).usage
        plain = gpt.chat.completions.create(model="gpt-plain", messages=ask()).usage
        responses = gpt.responses.create(model="gpt-reason", input="hi").usage
        off = claude.messages.create(model="claude-legacy", max_tokens=4096, messages=ask())
        on = claude.messages.create(
            model="claude-legacy",
            max_tokens=4096,
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=ask(),
        )
    finally:
        gpt.close()
        claude.close()
    assert (reasoning.completion_tokens, reasoning.completion_tokens_details.reasoning_tokens) == (
        64,
        32,
    )
    # ...and not when the effort says `none`.
    assert (none.completion_tokens, none.completion_tokens_details.reasoning_tokens) == (200, 0)
    assert (plain.completion_tokens, plain.completion_tokens_details.reasoning_tokens) == (200, 0)
    assert (
        responses.output_tokens,
        responses.output_tokens_details.reasoning_tokens,
    ) == (200, 100)
    # Claude thinks only when asked; its usage has no field for reasoning, the log has.
    assert (off.usage.output_tokens, on.usage.output_tokens) == (150, 150)
    with httpx.Client(base_url=url, timeout=15) as client:
        answer = client.post(
            "/google/v1beta/models/gemini-pro:generateContent",
            json={
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": -1}},
            },
        ).json()["usageMetadata"]
    assert (answer["thoughtsTokenCount"], answer["candidatesTokenCount"]) == (100, 100)


def test_the_usage_is_deterministic_and_the_same_in_a_stream(url: str) -> None:
    claude = claude_at(url)
    try:
        first = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        again = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        with claude.messages.stream(model="claude-plain", max_tokens=64, messages=ask()) as stream:
            final = stream.get_final_message()
    finally:
        claude.close()
    assert first.usage == again.usage == final.usage
    # The log keeps what was answered, as the directive it was answered by, on no channel.
    entry = [e for e in _entries(url) if e["stream"]][-1]
    assert (entry["channel"], entry["directive"]["output"], entry["provider"]) == (
        None,
        64,
        "anthropic",
    )
    assert entry["usage"]["output_tokens"] == 64


def _entries(url: str) -> list[dict[str, Any]]:
    with httpx.Client(base_url=url, timeout=15) as client:
        return client.get("/stuntllm/requests").json()["requests"]


def test_a_count_of_tokens_writes_nothing_to_the_cache(url: str) -> None:
    """A vendor counts without caching. So the request after a count still writes the cache,
    and the count agrees with what that request then reports, in every part."""
    claude = claude_at(url)
    system = [{"type": "text", "text": BIG_SYSTEM, "cache_control": {"type": "ephemeral"}}]
    try:
        counted = claude.messages.count_tokens(model="claude-plain", system=system, messages=ask())
        first = claude.messages.create(
            model="claude-plain", max_tokens=64, system=system, messages=ask()
        )
        second = claude.messages.create(
            model="claude-plain", max_tokens=64, system=system, messages=ask()
        )
    finally:
        claude.close()
    wrote = first.usage.cache_creation_input_tokens
    assert wrote >= 1024
    assert first.usage.cache_read_input_tokens == 0
    assert counted.input_tokens == (
        first.usage.input_tokens + wrote + first.usage.cache_read_input_tokens
    )
    assert second.usage.cache_read_input_tokens == wrote
    assert second.usage.cache_creation_input_tokens == 0


def test_a_directive_and_the_defaults_still_win_key_by_key(url: str) -> None:
    claude = claude_at(url)
    try:
        own = claude.messages.create(
            model="claude-plain",
            max_tokens=64,
            messages=ask('hi [[stuntllm:{"input": 7, "output": 3}]]'),
        )
    finally:
        claude.close()
    # A directive of the request's own scripts the whole answer, as it always did.
    assert (own.usage.input_tokens, own.usage.output_tokens) == (7, 3)

    providers = {"anthropic": PROVIDERS["anthropic"]}
    with running(providers=providers, usage=USAGE, defaults={"input": 100}) as mock:
        claude = claude_at(mock.url)
        try:
            defaulted = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        finally:
            claude.close()
        (entry,) = mock.requests()
    # The table's key is fixed; the stand-in fills the rest, under it.
    assert (defaulted.usage.input_tokens, defaulted.usage.output_tokens) == (100, 64)
    assert (entry["channel"], entry["directive"]["output"]) == ("defaults", 64)

    with running(providers=providers, usage=USAGE, defaults={"output": 300}) as mock:
        claude = claude_at(mock.url)
        try:
            fixed = claude.messages.create(model="claude-plain", max_tokens=4096, messages=ask())
        finally:
            claude.close()
    assert fixed.usage.output_tokens == 300


def test_a_fault_from_the_defaults_table_leaves_the_counted_usage_around_it() -> None:
    """Faults still come from `[defaults]`: a run can script its retries and keep the usage
    counted from each request that is answered."""
    providers = {"anthropic": PROVIDERS["anthropic"]}
    defaults = {"fault": "429", "fail_times": 1}
    with running(providers=providers, usage=USAGE, defaults=defaults) as mock:
        claude = claude_at(mock.url)
        try:
            with pytest.raises(anthropic.RateLimitError):
                claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
            retried = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
            assert retried.usage.output_tokens == 64
        finally:
            claude.close()
        entries = mock.requests()
    assert [entry["status"] for entry in entries] == [429, 200]
    assert entries[1]["usage"]["output_tokens"] == 64
    assert entries[1]["channel"] == "defaults"


def test_what_is_not_counted_from_a_prompt_keeps_the_default(url: str) -> None:
    """An embedding's usage is not counted from a prompt on any protocol: it keeps the default."""
    gpt = gpt_at(url)
    try:
        usage = gpt.embeddings.create(model="gpt-plain", input="hi").usage
    finally:
        gpt.close()
    assert (usage.prompt_tokens, usage.total_tokens) == (10, 10)


def test_with_no_provider_declared_the_usage_is_the_fixed_default() -> None:
    with running() as mock:
        claude = claude_at(mock.url)
        try:
            message = claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        finally:
            claude.close()
    assert (message.usage.input_tokens, message.usage.output_tokens) == (10, 5)
