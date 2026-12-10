"""openai_chat.codec: Chat Completions, read and written, without a server."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_chat.codec import OpenAIChatCodec
from stuntllm.tests.helpers import collect, parse_sse, plan_from

CODEC = OpenAIChatCodec()
PATH = "/v1/chat/completions"
REQUEST = {"model": "gpt-test"}
WEATHER = {"name": "get_weather", "input": {"city": "Paris"}}


def incoming(body: object) -> IncomingRequest:
    return IncomingRequest("POST", PATH, "chat", {}, (), (), json.dumps(body).encode())


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    plan = plan_from(CODEC, {**REQUEST, **request}, directive)
    return json.loads(CODEC.encode(plan).body)


def chunks_of(directive: dict[str, Any], **request: Any) -> list[dict[str, Any]]:
    plan = plan_from(CODEC, {**REQUEST, **request}, directive)
    frames = asyncio.run(collect(CODEC.stream(plan)))
    return [data for _, data in parse_sse(frames) if data != "[DONE]"]


def deltas_of(directive: dict[str, Any], **request: Any) -> list[dict[str, Any]]:
    return [chunk["choices"][0]["delta"] for chunk in chunks_of(directive, stream=True, **request)]


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/v1/chat/completions", "chat"),
        Route("POST", "/chat/completions", "chat"),
    )
    assert CODEC.name == "openai_chat"


def test_parse_reads_the_request() -> None:
    body = {**REQUEST, "stream": True, "stream_options": {"include_usage": True}}
    description = CODEC.parse(incoming(body))
    assert isinstance(description, RequestDescription)
    assert (description.protocol, description.operation, description.model) == (
        "openai_chat",
        "chat",
        "gpt-test",
    )
    assert (description.stream, description.include_usage) == (True, True)
    plain = CODEC.parse(incoming({**REQUEST, "stream_options": {"include_usage": False}}))
    assert (plain.stream, plain.include_usage) == (False, False)


def test_a_marker_is_looked_for_in_the_last_user_or_tool_message_then_metadata() -> None:
    body = {
        **REQUEST,
        "metadata": {"case": "x"},
        "messages": [
            {"role": "user", "content": "earlier"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function"}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "23C"},
        ],
    }
    turn, metadata = CODEC.parse(incoming(body)).body_markers
    assert turn == "23C"
    assert metadata == {"case": "x"}
    assert CODEC.parse(incoming(REQUEST)).body_markers == (None, None)


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming("text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the completion ---


def test_completion_body() -> None:
    plan = plan_from(CODEC, REQUEST, {"text": "Hello!", "input": 11, "output": 3})
    response = CODEC.encode(plan)
    assert response.status == 200
    assert dict(response.headers)["x-request-id"] == plan.id
    assert json.loads(response.body) == {
        "id": f"chatcmpl-{plan.id}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-test",
        "system_fingerprint": f"fp_{plan.id[:10]}",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!", "refusal": None},
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 3,
            "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def test_usage_names_the_details() -> None:
    directive = {
        "input": 1000,
        "output": 200,
        "cache_read": 300,
        "cache_write": 400,
        "reasoning": 50,
    }
    assert body_of(directive)["usage"] == {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "total_tokens": 1200,
        "prompt_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 400},
        "completion_tokens_details": {"reasoning_tokens": 50},
    }
    details = body_of({"cache_read": 300})["usage"]["prompt_tokens_details"]
    assert details == {"cached_tokens": 300}


def test_tool_calls_make_a_null_content_and_their_finish_reason() -> None:
    plan = plan_from(CODEC, REQUEST, {"text": "", "tool_calls": [WEATHER]})
    call = plan.blocks[0]
    choice = json.loads(CODEC.encode(plan).body)["choices"][0]
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"] == [
        {
            "id": f"call_{call.id}",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    assert choice["finish_reason"] == "tool_calls"
    both = body_of({"text": "calling", "tool_calls": [WEATHER]})["choices"][0]
    assert both["message"]["content"] == "calling"


def test_thinking_is_never_answered_as_text() -> None:
    """Chat Completions has no reasoning text: a reasoning count is all it reports."""
    body = body_of({"thinking": "hm", "reasoning": 7})
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "ok", "refusal": None}
    assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] == 7


def test_a_content_filter_is_a_finish_reason() -> None:
    choice = body_of({"text": "No", "fault": "content_filter"})["choices"][0]
    assert choice["message"]["content"] is None
    assert choice["finish_reason"] == "content_filter"


# --- the stream ---


def test_chunks_in_order() -> None:
    deltas = deltas_of({"text": "Hi there"})
    assert deltas == [
        {"role": "assistant", "content": ""},
        {"content": "Hi t"},
        {"content": "here"},
        {},
    ]
    chunks = chunks_of({"text": "Hi there"})
    assert [chunk["choices"][0]["finish_reason"] for chunk in chunks] == [None, None, None, "stop"]
    assert not any("usage" in chunk for chunk in chunks)
    assert {chunk["id"] for chunk in chunks} == {chunks[0]["id"]}
    assert chunks[0]["object"] == "chat.completion.chunk"


def test_the_usage_chunk_comes_only_when_asked_for() -> None:
    asked = {"input": 7, "output": 2}
    plain = chunks_of(asked)
    assert plain[-1]["choices"][0]["finish_reason"] == "stop"
    chunks = chunks_of(asked, stream_options={"include_usage": True})
    usage = chunks[-1]
    assert usage["choices"] == []
    assert usage["usage"]["prompt_tokens"] == 7
    assert [chunk["choices"][0]["finish_reason"] for chunk in chunks[:-1]] == [None, None, "stop"]


def test_tool_call_chunks_split_the_arguments() -> None:
    plan = plan_from(CODEC, {**REQUEST, "stream": True}, {"text": "", "tool_calls": [WEATHER]})
    frames = asyncio.run(collect(CODEC.stream(plan)))
    chunks = [data for _, data in parse_sse(frames) if data != "[DONE]"]
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert deltas[1] == {
        "tool_calls": [
            {
                "index": 0,
                "id": f"call_{plan.blocks[0].id}",
                "type": "function",
                "function": {"name": "get_weather", "arguments": ""},
            }
        ]
    }
    fragments = [delta["tool_calls"][0]["function"]["arguments"] for delta in deltas[2:-1]]
    assert "".join(fragments) == '{"city":"Paris"}'
    assert all(len(fragment) <= 4 for fragment in fragments)
    assert deltas[-2]["tool_calls"][0]["index"] == 0
    assert deltas[-1] == {}


def test_two_tool_calls_are_indexed_apart() -> None:
    calls = [{"name": "a", "input": {"x": 1}}, {"name": "b", "input": {}}]
    deltas = deltas_of({"text": "", "tool_calls": calls})
    openings = [
        delta["tool_calls"][0] for delta in deltas if "id" in delta.get("tool_calls", [{}])[0]
    ]
    assert [opening["index"] for opening in openings] == [0, 1]
    assert [opening["function"]["name"] for opening in openings] == ["a", "b"]


def test_the_frames_are_data_lines_ended_by_done() -> None:
    plan = plan_from(CODEC, {**REQUEST, "stream": True}, {"text": "ok"})
    frames = asyncio.run(collect(CODEC.stream(plan)))
    assert frames[-1] == b"data: [DONE]\n\n"
    assert all(frame.startswith(b"data: {") for frame in frames[:-1])
    headers = dict(CODEC.stream_headers(plan))
    assert headers["content-type"] == "text/event-stream; charset=utf-8"
    assert headers["x-request-id"] == plan.id


def test_the_in_stream_error_is_a_data_frame() -> None:
    plan = plan_from(CODEC, REQUEST)
    frame = CODEC.stream_error(plan, ErrorKind.OVERLOADED, 3)
    error = parse_sse([frame])[0][1]["error"]
    assert error["type"] == "server_error"
    assert error["code"] is None
    assert error["message"] == "The engine is currently overloaded, please try again later."


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "type_", "code", "param"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "invalid_request_error", None, None),
        (ErrorKind.UNAUTHORIZED, 401, "invalid_request_error", "invalid_api_key", None),
        (
            ErrorKind.CONTEXT_TOO_LONG,
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "messages",
        ),
        (ErrorKind.RATE_LIMIT, 429, "requests", "rate_limit_exceeded", None),
        (ErrorKind.SERVER_ERROR, 500, "server_error", None, None),
        (ErrorKind.OVERLOADED, 503, "server_error", None, None),
    ],
)
def test_errors_in_openais_format(
    kind: ErrorKind, status: int, type_: str, code: str | None, param: str | None
) -> None:
    response = CODEC.error(kind)
    assert response.status == status
    error = json.loads(response.body)["error"]
    assert error["message"]
    assert (error["type"], error["code"], error["param"]) == (type_, code, param)
    assert dict(response.headers)["x-request-id"]


def test_an_error_may_carry_the_servers_own_text_status_and_retry_after() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, "input: invalid", status=422)
    error = json.loads(response.body)["error"]
    assert (response.status, error["message"]) == (422, "input: invalid")
    limited = dict(CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7).headers)
    assert limited["retry-after"] == "7"
    assert limited["x-ratelimit-remaining-requests"] == "0"
    assert limited["x-ratelimit-limit-requests"] == "5000"
    plain = dict(CODEC.error(ErrorKind.SERVER_ERROR).headers)
    assert plain["x-ratelimit-remaining-requests"] == "4999"
    assert "retry-after" not in plain


def test_an_overload_is_a_503_even_when_the_test_names_anthropics_529() -> None:
    named = CODEC.error(ErrorKind.OVERLOADED, status=529)
    assert named.status == 503


def test_a_plan_that_fails_with_a_content_filter_is_a_complete_answer() -> None:
    plan = plan_from(CODEC, REQUEST, {"text": "No", "fault": "content_filter"})
    response: Response = CODEC.encode(plan)
    assert response.status == 200
