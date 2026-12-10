"""openai_compatible.codec: Chat Completions with a provider's differences, without a server.

DeepSeek has no official client library of its own: it is spoken to with OpenAI's SDK or with
plain HTTP. So this codec is checked over plain HTTP in `test_http.py`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_compatible.codec import OpenAICompatibleCodec
from stuntllm.protocols.openai_compatible.profiles import DEEPSEEK, profile_named
from stuntllm.tests.helpers import collect, counter, parse_sse

CODEC = OpenAICompatibleCodec()
PATH = "/deepseek/chat/completions"
REASONER = {"model": "deepseek-reasoner", "messages": [{"role": "user", "content": "hello"}]}
CHAT = {"model": "deepseek-chat", "messages": [{"role": "user", "content": "hello"}]}


def plan_for(
    body: dict[str, Any], directive: dict[str, Any] | None = None, path: str = PATH
) -> ResponsePlan:
    operation = "deepseek/chat"
    request = IncomingRequest("POST", path, operation, {}, (), (), json.dumps(body).encode())
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY)
    return build_plan(
        resolved.directive,
        CODEC.parse(request),
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def body_of(directive: dict[str, Any], body: dict[str, Any] | None = None) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_for(body or CHAT, directive)).body)


def chunks_of(directive: dict[str, Any], body: dict[str, Any]) -> list[dict[str, Any]]:
    plan = plan_for(body, directive)
    return [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(plan))))][:-1]


# --- routes and parsing ---


def test_routes_one_prefix_per_provider() -> None:
    assert CODEC.routes() == (
        Route("POST", "/deepseek/chat/completions", "deepseek/chat"),
        Route("POST", "/deepseek/v1/chat/completions", "deepseek/chat"),
    )
    assert CODEC.name == "openai_compatible"
    assert CODEC.rate_limit_headers == (), "DeepSeek reports no rate limits in its headers"


def test_an_unknown_provider_is_not_a_profile() -> None:
    assert profile_named("deepseek") is DEEPSEEK
    assert profile_named("other") is None


def test_a_request_is_read_as_chat_completions_and_names_its_default_model() -> None:
    body = {**CHAT, "stream": True, "stream_options": {"include_usage": True}}
    description = CODEC.parse(
        IncomingRequest("POST", PATH, "deepseek/chat", {}, (), (), json.dumps(body).encode())
    )
    assert isinstance(description, RequestDescription)
    assert (description.protocol, description.operation, description.model) == (
        "openai_compatible",
        "deepseek/chat",
        "deepseek-chat",
    )
    assert (description.stream, description.include_usage) == (True, True)
    assert description.body_markers == ("hello", None)
    unnamed = plan_for({**CHAT, "model": None}).request
    assert unnamed.model == "deepseek-chat"


def test_the_request_says_whether_the_model_reasons() -> None:
    assert plan_for(REASONER).request.reasoning.enabled is True
    assert plan_for(CHAT).request.reasoning.enabled is False
    asked = {**CHAT, "thinking": {"type": "enabled"}}
    assert plan_for(asked).request.reasoning.enabled is True
    off = {**CHAT, "thinking": {"type": "disabled"}}
    assert plan_for(off).request.reasoning.enabled is False


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(IncomingRequest("POST", PATH, "deepseek/chat", {}, (), (), b"text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the completion ---


def test_the_usage_says_what_the_prompt_cache_hit_and_missed() -> None:
    usage = body_of({"input": 1000, "output": 200, "cache_read": 300})["usage"]
    assert usage == {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "total_tokens": 1200,
        "prompt_cache_hit_tokens": 300,
        "prompt_cache_miss_tokens": 700,
        "prompt_tokens_details": {"cached_tokens": 300},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }


def test_without_a_cache_the_whole_prompt_is_a_miss() -> None:
    usage = body_of({})["usage"]
    assert (usage["prompt_cache_hit_tokens"], usage["prompt_cache_miss_tokens"]) == (0, 10)
    assert usage["prompt_tokens"] == 10


def test_a_cache_count_above_the_prompt_leaves_no_negative_miss() -> None:
    usage = body_of({"input": 10, "cache_read": 30})["usage"]
    assert usage["prompt_cache_miss_tokens"] == 0
    assert usage["prompt_cache_hit_tokens"] == 30


def test_the_rest_is_chat_completions() -> None:
    body = body_of({"text": "Hello!", "reasoning": 50})
    assert body["object"] == "chat.completion"
    assert body["model"] == "deepseek-chat"
    assert body["choices"][0]["message"] == {
        "role": "assistant",
        "content": "Hello!",
        "refusal": None,
    }
    assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] == 50
    plan = plan_for(CHAT, {})
    assert dict(CODEC.encode(plan).headers) == {
        "content-type": "application/json",
        "x-request-id": plan.id,
    }


def test_the_reasoning_is_a_field_of_the_message_when_the_model_reasons() -> None:
    asked = {**REASONER, "thinking": {"type": "enabled"}}
    message = body_of({"thinking": "first the weather", "text": "calling"}, asked)["choices"][0][
        "message"
    ]
    assert message == {
        "role": "assistant",
        "content": "calling",
        "refusal": None,
        "reasoning_content": "first the weather",
    }
    by_request = body_of(
        {"thinking": "first the weather"}, {**CHAT, "thinking": {"type": "enabled"}}
    )
    assert by_request["choices"][0]["message"]["reasoning_content"] == "first the weather"
    plain = body_of({"thinking": "first the weather"}, CHAT)["choices"][0]["message"]
    assert "reasoning_content" not in plain, "a model that was not asked to reason reports none"


def test_a_tool_call_in_the_providers_shape() -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    body = body_of({"text": "", "tool_calls": [call]})
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_a_content_filter_is_a_finish_reason() -> None:
    choice = body_of({"fault": "content_filter"})["choices"][0]
    assert (choice["finish_reason"], choice["message"]["content"]) == ("content_filter", None)


# --- the stream ---


def test_the_reasoning_arrives_first_in_deltas_of_its_own() -> None:
    deltas = [
        chunk["choices"][0]["delta"]
        for chunk in chunks_of({"thinking": "first the weather", "text": "calling"}, REASONER)
    ]
    assert deltas[0] == {"role": "assistant", "content": ""}
    reasoning = [delta["reasoning_content"] for delta in deltas if "reasoning_content" in delta]
    assert "".join(reasoning) == "first the weather"
    assert all(len(piece) <= 4 for piece in reasoning)
    assert [delta for delta in deltas if delta.get("content")] == [
        {"content": "call"},
        {"content": "ing"},
    ]
    last = deltas[-1]
    assert last == {}


def test_no_reasoning_deltas_when_the_model_was_not_asked_to_reason() -> None:
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks_of({"thinking": "hm"}, CHAT)]
    assert not any("reasoning_content" in delta for delta in deltas)


def test_the_usage_chunk_carries_the_cache_fields_and_the_stream_ends_with_done() -> None:
    body = {**REASONER, "stream": True, "stream_options": {"include_usage": True}}
    plan = plan_for(body, {"input": 20, "cache_read": 5})
    frames = asyncio.run(collect(CODEC.stream(plan)))
    assert frames[-1] == b"data: [DONE]\n\n"
    last = [data for _, data in parse_sse(frames)][-2]
    assert last["choices"] == []
    assert last["usage"]["prompt_cache_hit_tokens"] == 5
    assert last["usage"]["prompt_cache_miss_tokens"] == 15
    headers = dict(CODEC.stream_headers(plan))
    assert headers["content-type"] == "text/event-stream; charset=utf-8"
    assert not [name for name in headers if "ratelimit" in name]


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "type_", "code"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "invalid_request_error", "invalid_request_error"),
        (ErrorKind.UNAUTHORIZED, 401, "authentication_error", "invalid_request_error"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "invalid_request_error", "invalid_request_error"),
        (ErrorKind.RATE_LIMIT, 429, "rate_limit_error", "rate_limit_exceeded"),
        (ErrorKind.SERVER_ERROR, 500, "server_error", "server_error"),
        (ErrorKind.OVERLOADED, 503, "server_error", "server_error"),
    ],
)
def test_errors_in_the_providers_format(
    kind: ErrorKind, status: int, type_: str, code: str
) -> None:
    response = CODEC.error(kind)
    assert response.status == status
    error = json.loads(response.body)["error"]
    assert (error["type"], error["code"]) == (type_, code)
    assert error["message"]
    assert dict(response.headers)["x-request-id"]


def test_an_error_may_carry_the_servers_own_text_status_and_retry_after() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, "input: invalid", status=422)
    assert (response.status, json.loads(response.body)["error"]["message"]) == (
        422,
        "input: invalid",
    )
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=9)
    assert dict(limited.headers)["retry-after"] == "9"
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503


def test_the_in_stream_error() -> None:
    frame = CODEC.stream_error(plan_for(CHAT, {}), ErrorKind.OVERLOADED, 2)
    assert parse_sse([frame])[0][1]["error"]["code"] == "server_error"
