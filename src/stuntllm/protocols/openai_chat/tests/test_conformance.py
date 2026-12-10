"""OpenAI's official SDK as the client: an answer is right only if the SDK parses it."""

from __future__ import annotations

import json
from typing import Any

import openai
import pytest
from openai import OpenAI

MODEL = "gpt-test"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> list[dict[str, Any]]:
    return [{"role": "user", "content": f"hello {marker(**directive)}"}]


def client_at(server_url: str, **options: Any) -> OpenAI:
    return OpenAI(base_url=f"{server_url}/v1", api_key="stuntllm-test-key", **options)


def test_completion(openai_client: OpenAI) -> None:
    completion = openai_client.chat.completions.create(model=MODEL, messages=ask())
    assert completion.object == "chat.completion"
    assert completion.model == MODEL
    assert completion.id.startswith("chatcmpl-")
    assert completion.choices[0].message.role == "assistant"
    assert completion.choices[0].message.content == "ok"
    assert completion.choices[0].finish_reason == "stop"


def test_every_usage_field(openai_client: OpenAI) -> None:
    directive = {"input": 1000, "output": 200, "cache_read": 300, "reasoning": 50}
    usage = openai_client.chat.completions.create(model=MODEL, messages=ask(**directive)).usage
    assert usage is not None
    assert usage.prompt_tokens == 1000
    assert usage.completion_tokens == 200
    assert usage.total_tokens == 1200
    assert usage.prompt_tokens_details.cached_tokens == 300
    assert usage.completion_tokens_details.reasoning_tokens == 50


def test_tool_call(openai_client: OpenAI) -> None:
    tools = [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }
    ]
    call = {"name": "get_weather", "input": {"city": "Paris", "days": 3}}
    message = (
        openai_client.chat.completions.create(
            model=MODEL, messages=ask(text="", tool_calls=[call]), tools=tools
        )
        .choices[0]
        .message
    )
    assert message.content is None
    assert len(message.tool_calls) == 1
    tool_call = message.tool_calls[0]
    assert tool_call.id.startswith("call_")
    assert tool_call.type == "function"
    assert tool_call.function.name == "get_weather"
    assert json.loads(tool_call.function.arguments) == {"city": "Paris", "days": 3}


def test_stream(openai_client: OpenAI) -> None:
    stream = openai_client.chat.completions.create(
        model=MODEL, messages=ask(text="Hello there", input=7, output=2), stream=True
    )
    chunks = list(stream)
    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert text == "Hello there"
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices][-1] == "stop"
    assert {chunk.id for chunk in chunks} == {chunks[0].id}
    assert all(chunk.object == "chat.completion.chunk" for chunk in chunks)


def test_the_usage_chunk_comes_only_when_asked_for(openai_client: OpenAI) -> None:
    plain = list(
        openai_client.chat.completions.create(
            model=MODEL, messages=ask(input=7), stream=True, stream_options={"include_usage": False}
        )
    )
    assert not any(chunk.usage for chunk in plain)
    asked = list(
        openai_client.chat.completions.create(
            model=MODEL,
            messages=ask(input=7, output=2),
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    usage = asked[-1].usage
    assert asked[-1].choices == []
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens) == (7, 2)


def test_tool_arguments_arrive_in_a_stream_split(openai_client: OpenAI) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    stream = openai_client.chat.completions.create(
        model=MODEL, messages=ask(text="", tool_calls=[call]), stream=True
    )
    pieces = [
        tool_call.function.arguments
        for chunk in stream
        for choice in chunk.choices
        for tool_call in choice.delta.tool_calls or []
        if tool_call.function and tool_call.function.arguments
    ]
    assert len(pieces) > 1
    assert json.loads("".join(pieces)) == {"city": "Paris"}


def test_rate_limit(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="429", retry_after=0))
    assert caught.value.status_code == 429
    assert caught.value.code == "rate_limit_exceeded"


def test_overloaded(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIStatusError) as caught:
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="529"))
    assert caught.value.status_code == 503


def test_server_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.InternalServerError) as caught:
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="500"))
    assert caught.value.status_code == 500


def test_context_too_long(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="context_too_long"))
    assert caught.value.code == "context_length_exceeded"
    assert caught.value.param == "messages"


def test_unauthorized(openai_client: OpenAI) -> None:
    with pytest.raises(openai.AuthenticationError) as caught:
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="unauthorized"))
    assert caught.value.status_code == 401


def test_content_filter(openai_client: OpenAI) -> None:
    choice = openai_client.chat.completions.create(
        model=MODEL, messages=ask(text="No", fault="content_filter")
    ).choices[0]
    assert choice.finish_reason == "content_filter"
    assert not choice.message.content


def test_a_bad_directive_says_what_is_wrong(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="teapot"))
    assert "fault" in caught.value.message
    assert "body channel" in caught.value.message


def test_a_retry_succeeds_once_the_fault_is_spent(server_url: str) -> None:
    client = client_at(server_url, max_retries=2)
    try:
        completion = client.chat.completions.create(
            model=MODEL, messages=ask(fault="500", fail_times=1, tag="retry")
        )
    finally:
        client.close()
    assert completion.choices[0].finish_reason == "stop"


def test_reset_is_a_connection_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIConnectionError):
        openai_client.chat.completions.create(model=MODEL, messages=ask(fault="reset"))


def test_a_cut_stream_ends_before_done(openai_client: OpenAI) -> None:
    seen: list[str] = []

    def read() -> None:
        stream = openai_client.chat.completions.create(
            model=MODEL, messages=ask(text="abcdefghijkl", fault="cut"), stream=True
        )
        seen.extend(chunk.object for chunk in stream)

    with pytest.raises(openai.APIConnectionError):
        read()
    assert seen
    assert len(seen) < 5


def test_midstream_raises_the_streams_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIError) as caught:
        list(
            openai_client.chat.completions.create(
                model=MODEL, messages=ask(text="abcdefghijkl", fault="midstream"), stream=True
            )
        )
    assert "overloaded" in str(caught.value).lower()


def test_the_short_route_under_a_label(server_url: str, http: Any) -> None:
    client = client_at(f"{server_url}/dep-a", max_retries=0)
    try:
        client.chat.completions.create(model=MODEL, messages=ask(tag="short"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "short"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["path"]) == (
        "dep-a",
        "openai_chat",
        "/dep-a/v1/chat/completions",
    )
