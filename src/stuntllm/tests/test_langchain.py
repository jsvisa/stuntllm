"""LangChain's chat models on the mock: the `langchain` target of the compatibility matrix.

LangChain is an optional dependency, installed with `uv sync --group langchain`; without it
this module skips. Each case is one thing a LangChain application does with a provider, and
the mock's log says that the request reached it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from stuntllm.testing import Running

openai = pytest.importorskip("openai")
langchain_openai = pytest.importorskip("langchain_openai")
langchain_anthropic = pytest.importorskip("langchain_anthropic")
anthropic = pytest.importorskip("anthropic")

PROVIDERS = ("openai_chat", "openai_responses", "anthropic_messages")
TOOL = {
    "name": "get_weather",
    "description": "The weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def model(provider: str, url: str) -> Any:
    if provider == "anthropic_messages":
        return langchain_anthropic.ChatAnthropic(
            model="claude-sonnet-4-5", base_url=url, api_key="stuntllm", max_retries=0
        )
    return langchain_openai.ChatOpenAI(
        model="gpt-4o",
        base_url=url + "/v1",
        api_key="stuntllm",
        max_retries=0,
        stream_usage=True,
        use_responses_api=provider == "openai_responses",
    )


def prompt(**directive: Any) -> str:
    return f"What is the weather in Paris? [[stuntllm:{json.dumps(directive)}]]"


def reached(stuntllm: Running, tag: str) -> None:
    assert stuntllm.requests(tag=tag), "no request of the case reached the mock"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_text_answer(stuntllm: Running, provider: str) -> None:
    answer = model(provider, stuntllm.url).invoke(prompt(text="hello", tag="text"))
    assert answer.text == "hello"
    reached(stuntllm, "text")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_stream(stuntllm: Running, provider: str) -> None:
    chunks = model(provider, stuntllm.url).stream(prompt(text="hello there", tag="stream"))
    assert "".join(chunk.text for chunk in chunks) == "hello there"
    reached(stuntllm, "stream")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_tool_call(stuntllm: Running, provider: str) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    bound = model(provider, stuntllm.url).bind_tools([TOOL])
    answer = bound.invoke(prompt(text="", tool_calls=[call], tag="tool"))
    assert [(one["name"], one["args"]) for one in answer.tool_calls] == [
        ("get_weather", {"city": "Paris"})
    ]
    reached(stuntllm, "tool")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_scripted_usage_is_read_back(stuntllm: Running, provider: str) -> None:
    asked = prompt(input=1000, output=200, cache_read=300, tag="usage")
    usage = model(provider, stuntllm.url).invoke(asked).usage_metadata
    # LangChain's input is the whole of it: Anthropic counts the cached part beside `input`.
    assert usage["input_tokens"] == (1300 if provider == "anthropic_messages" else 1000)
    assert usage["output_tokens"] == 200
    assert usage["input_token_details"]["cache_read"] == 300
    reached(stuntllm, "usage")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_error_is_the_sdks_own(stuntllm: Running, provider: str) -> None:
    error = anthropic.RateLimitError if provider == "anthropic_messages" else openai.RateLimitError
    with pytest.raises(error):
        model(provider, stuntllm.url).invoke(prompt(fault="429", tag="error"))
    reached(stuntllm, "error")
