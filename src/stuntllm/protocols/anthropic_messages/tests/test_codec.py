"""anthropic_messages.codec: the Messages shape, read and written, without a server."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, ToolCallBlock, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import message
from stuntllm.protocols.anthropic_compat.message import SIGNATURE_PREFIX
from stuntllm.protocols.anthropic_messages.codec import AnthropicMessagesCodec
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.tests.helpers import collect, counter, parse_sse

CODEC = AnthropicMessagesCodec()
MESSAGES = "/v1/messages"
COUNT_TOKENS = "/v1/messages/count_tokens"
OPERATIONS = {MESSAGES: "messages", COUNT_TOKENS: "count_tokens"}


def incoming(body: object, path: str = MESSAGES) -> IncomingRequest:
    return IncomingRequest(
        method="POST",
        path=path,
        operation=OPERATIONS[path],
        params={},
        query=(),
        headers=(),
        body=json.dumps(body).encode(),
    )


def plan_for(
    directive: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
    path: str = MESSAGES,
) -> ResponsePlan:
    description = CODEC.parse(incoming(body or {"model": "claude-test", "max_tokens": 10}, path))
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY if directive else None)
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def frames_of(plan: ResponsePlan) -> list[bytes]:
    return asyncio.run(collect(CODEC.stream(plan)))


def events_of(plan: ResponsePlan) -> list[tuple[str | None, dict[str, Any]]]:
    return [(event, data) for event, data in parse_sse(frames_of(plan))]


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/v1/messages", "messages"),
        Route("POST", "/v1/messages/count_tokens", "count_tokens"),
    )
    assert CODEC.name == "anthropic_messages"


def test_parse_reads_the_request() -> None:
    body = {
        "model": "claude-test",
        "max_tokens": 10,
        "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "Hi"}],
    }
    description = CODEC.parse(incoming(body))
    assert isinstance(description, RequestDescription)
    assert (description.protocol, description.operation, description.model) == (
        "anthropic_messages",
        "messages",
        "claude-test",
    )
    assert description.stream is True
    assert (description.reasoning.enabled, description.reasoning.summary) == (True, False)


@pytest.mark.parametrize(
    "thinking",
    [None, "enabled", {"type": "disabled"}, {"type": "adaptive"}, {"type": "enabled"}],
)
def test_thinking_is_enabled_only_by_its_own_field(thinking: object) -> None:
    body = {"model": "m", "thinking": thinking}
    enabled = isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
    assert CODEC.parse(incoming(body)).reasoning.enabled is enabled


def test_a_marker_is_looked_for_in_the_last_user_turn_then_metadata() -> None:
    body = {
        "model": "m",
        "metadata": {"user_id": "u-1"},
        "messages": [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "23C"},
                    {"type": "text", "text": "and now?"},
                ],
            },
        ],
    }
    turn, metadata = CODEC.parse(incoming(body)).body_markers
    assert turn == body["messages"][-1]["content"]
    assert metadata == {"user_id": "u-1"}
    assert CODEC.parse(incoming({"model": "m"})).body_markers == (None, None)


def test_count_tokens_is_its_own_operation() -> None:
    description = CODEC.parse(incoming({"model": "m"}, COUNT_TOKENS))
    assert description.operation == "count_tokens"


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming([1, 2]))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    assert "JSON object" in caught.value.message
    assert CODEC.parse(incoming({"max_tokens": 5})).model == ""


# --- the message ---


def test_message_body() -> None:
    plan = plan_for({"text": "Hello!", "input": 11, "output": 3})
    response = CODEC.encode(plan)
    assert response.status == 200
    assert ("content-type", "application/json") in response.headers
    assert response.headers[0][0] == "content-type"
    assert response.headers[-1][0] == "anthropic-ratelimit-output-tokens-remaining"
    assert json.loads(response.body) == {
        "id": f"msg_{plan.id}",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": "Hello!"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 11,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 3,
        },
    }


def test_usage_names_the_cache_sides() -> None:
    directive = {"input": 2095, "cache_read": 1024, "cache_write": 512, "output": 503}
    usage = json.loads(CODEC.encode(plan_for(directive)).body)["usage"]
    assert usage == {
        "input_tokens": 2095,
        "cache_creation_input_tokens": 512,
        "cache_read_input_tokens": 1024,
        "output_tokens": 503,
    }


def test_iterations_are_listed_in_the_usage() -> None:
    directive = {
        "iterations": [
            {"type": "message", "input": 10, "output": 1},
            {"type": "advisor_message", "model": "advisor", "input": 5, "output": 2},
        ]
    }
    usage = json.loads(CODEC.encode(plan_for(directive)).body)["usage"]
    assert usage["input_tokens"] == 10
    assert usage["output_tokens"] == 1
    assert usage["iterations"] == [
        {
            "type": "message",
            "input_tokens": 10,
            "output_tokens": 1,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        {
            "type": "advisor_message",
            "model": "advisor",
            "input_tokens": 5,
            "output_tokens": 2,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    ]


def test_a_tool_use_block_and_its_stop_reason() -> None:
    plan = plan_for(
        {"text": "", "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}]}
    )
    body = json.loads(CODEC.encode(plan).body)
    assert body["content"] == [
        {
            "type": "tool_use",
            "id": f"toolu_{plan.blocks[0].id}",  # type: ignore[union-attr]
            "name": "get_weather",
            "input": {"city": "Paris"},
        }
    ]
    assert body["stop_reason"] == "tool_use"


def test_thinking_is_a_signed_first_block_and_only_when_enabled() -> None:
    directive = {"thinking": "Let me think.", "text": "Sure!"}
    blocks = json.loads(CODEC.encode(plan_for(directive)).body)["content"]
    assert [block["type"] for block in blocks] == ["text"]
    enabled = {"model": "m", "thinking": {"type": "enabled", "budget_tokens": 1024}}
    blocks = json.loads(CODEC.encode(plan_for(directive, enabled)).body)["content"]
    assert [block["type"] for block in blocks] == ["thinking", "text"]
    assert blocks[0]["thinking"] == "Let me think."
    assert blocks[0]["signature"].startswith(SIGNATURE_PREFIX)


def test_count_tokens_answers_the_input_count() -> None:
    response = CODEC.encode(plan_for({"input": 21}, path=COUNT_TOKENS))
    assert json.loads(response.body) == {"input_tokens": 21}
    assert json.loads(CODEC.encode(plan_for(path=COUNT_TOKENS)).body) == {"input_tokens": 10}


def test_a_content_filter_is_a_refusal_with_no_content() -> None:
    body = json.loads(CODEC.encode(plan_for({"text": "No", "fault": "content_filter"})).body)
    assert (body["content"], body["stop_reason"]) == ([], "refusal")


# --- the stream ---


def test_text_events_in_order() -> None:
    events = events_of(plan_for({"text": "Hi there", "input": 25, "output": 5}))
    assert [name for name, _ in events] == [
        "message_start",
        "content_block_start",
        "ping",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    started = events[0][1]["message"]
    assert started["content"] == []
    assert started["stop_reason"] is None
    assert started["usage"] == {
        "input_tokens": 25,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 1,
    }
    assert events[1][1] == {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    }
    assert [data["delta"] for _, data in events[3:5]] == [
        {"type": "text_delta", "text": "Hi t"},
        {"type": "text_delta", "text": "here"},
    ]
    assert events[6][1] == {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 5},
    }
    assert events[7][1] == {"type": "message_stop"}
    assert all(data["type"] == name for name, data in events)


def test_each_frame_is_a_named_server_sent_event() -> None:
    frames = frames_of(plan_for({"text": "ok"}))
    assert frames[0].startswith(
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_'
    )
    assert all(frame.endswith(b"\n\n") and b"\n\ndata" not in frame for frame in frames)


def test_a_stream_without_content_has_no_blocks_to_open() -> None:
    events = events_of(plan_for({"text": ""}))
    assert [name for name, _ in events] == ["message_start", "message_delta", "message_stop"]


def test_tool_arguments_arrive_in_fragments() -> None:
    directive = {"text": "", "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}]}
    plan = plan_for(directive)
    call = plan.blocks[0]
    assert isinstance(call, ToolCallBlock)
    events = events_of(plan)
    opening = events[1][1]
    assert opening["content_block"] == {
        "type": "tool_use",
        "id": f"toolu_{call.id}",
        "name": "get_weather",
        "input": {},
    }
    fragments = [
        data["delta"]["partial_json"] for name, data in events if name == "content_block_delta"
    ]
    assert "".join(fragments) == '{"city":"Paris"}'
    assert all(len(fragment) <= 4 for fragment in fragments)
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"


def test_thinking_arrives_as_thinking_then_signature_deltas() -> None:
    enabled = {"model": "m", "thinking": {"type": "enabled", "budget_tokens": 1024}}
    events = events_of(plan_for({"thinking": "Hmm", "text": "ok"}, enabled))
    deltas = [data["delta"] for name, data in events if name == "content_block_delta"]
    assert deltas[0] == {"type": "thinking_delta", "thinking": "Hmm"}
    assert deltas[1]["type"] == "signature_delta"
    assert deltas[1]["signature"].startswith(SIGNATURE_PREFIX)
    assert deltas[2] == {"type": "text_delta", "text": "ok"}
    assert events[1][1]["content_block"] == {"type": "thinking", "thinking": "", "signature": ""}


def test_the_stream_headers() -> None:
    headers = dict(CODEC.stream_headers(plan_for()))
    assert headers["content-type"] == "text/event-stream; charset=utf-8"
    assert headers["request-id"].startswith("req_")
    assert "anthropic-ratelimit-requests-limit" in headers


def test_the_in_stream_error_is_an_error_event() -> None:
    frame = CODEC.stream_error(plan_for(), ErrorKind.OVERLOADED, 0)
    assert frame == (
        b'event: error\ndata: {"type":"error",'
        b'"error":{"type":"overloaded_error","message":"Overloaded"}}\n\n'
    )


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "type_"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "invalid_request_error"),
        (ErrorKind.UNAUTHORIZED, 401, "authentication_error"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "invalid_request_error"),
        (ErrorKind.RATE_LIMIT, 429, "rate_limit_error"),
        (ErrorKind.SERVER_ERROR, 500, "api_error"),
        (ErrorKind.OVERLOADED, 529, "overloaded_error"),
    ],
)
def test_errors_in_anthropics_format(kind: ErrorKind, status: int, type_: str) -> None:
    response = CODEC.error(kind)
    body = json.loads(response.body)
    assert response.status == status
    assert body["type"] == "error"
    assert body["error"]["type"] == type_
    assert body["error"]["message"]
    assert dict(response.headers)["request-id"].startswith("req_")


def test_an_error_may_carry_the_servers_own_text_and_status() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, "input: invalid", status=422)
    assert response.status == 422
    assert json.loads(response.body)["error"]["message"] == "input: invalid"


def test_a_rate_limit_says_how_long_to_wait() -> None:
    response = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    headers = dict(response.headers)
    assert headers["retry-after"] == "7"
    assert headers["anthropic-ratelimit-requests-remaining"] == "0"
    assert CODEC.error(ErrorKind.RATE_LIMIT).headers[-1] == ("retry-after", "1")


def test_every_error_kind_has_an_answer() -> None:
    for kind in message.ERRORS:
        response: Response = CODEC.error(kind)
        assert json.loads(response.body)["error"]["type"]
