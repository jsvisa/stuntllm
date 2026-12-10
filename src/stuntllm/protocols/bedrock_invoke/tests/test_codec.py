"""bedrock_invoke.codec: InvokeModel, read and written, without a server."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from typing import Any

import pytest

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_invoke.codec import BedrockInvokeCodec
from stuntllm.tests import samples
from stuntllm.tests.helpers import collect, counter

CODEC = BedrockInvokeCodec()
MODEL_ID = "anthropic.claude-test-v1:0"
PATH = "/model/{modelId}/invoke"
STREAM_PATH = "/model/{modelId}/invoke-with-response-stream"
OPERATIONS = {PATH: "invoke", STREAM_PATH: "invoke_stream"}
SIGV4 = (
    "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
    "SignedHeaders=content-type;host;x-amz-date, Signature=" + "a1" * 32
)
REQUEST = {"max_tokens": 64, "messages": [{"role": "user", "content": "hello"}]}


def incoming(body: object, path: str = PATH, authorization: str | None = SIGV4) -> IncomingRequest:
    headers = () if authorization is None else (("authorization", authorization),)
    return IncomingRequest(
        "POST",
        path,
        OPERATIONS[path],
        {"modelId": MODEL_ID},
        (),
        headers,
        json.dumps(body).encode(),
    )


def plan_of(directive: dict[str, Any], path: str = PATH, **request: Any) -> Any:
    from stuntllm.core.directives import Channel, Resolved, parse_directive
    from stuntllm.core.plan import build_plan

    description = CODEC.parse(incoming({**REQUEST, **request}, path))
    resolved = Resolved(parse_directive(directive), Channel.BODY if directive else None)
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def chunks_of(directive: dict[str, Any], **request: Any) -> list[dict[str, Any]]:
    frames = asyncio.run(collect(CODEC.stream(plan_of(directive, STREAM_PATH, **request))))
    return [data for _, data in samples.aws_events_of(b"".join(frames))]


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/model/{modelId}/invoke", "invoke"),
        Route("POST", "/model/{modelId}/invoke-with-response-stream", "invoke_stream"),
    )
    assert CODEC.name == "bedrock_invoke"


def test_parse_reads_the_request() -> None:
    body = {
        **REQUEST,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "metadata": {"user_id": "u-1"},
    }
    description = CODEC.parse(incoming(body))
    assert isinstance(description, RequestDescription)
    assert (description.protocol, description.operation, description.model) == (
        "bedrock_invoke",
        "invoke",
        MODEL_ID,
    )
    assert (description.stream, description.reasoning.enabled) == (False, True)
    assert description.body_markers == ("hello", {"user_id": "u-1"})
    assert CODEC.parse(incoming(REQUEST, STREAM_PATH)).stream is True


@pytest.mark.parametrize("authorization", [None, "Bearer sk-test", "AWS4-HMAC-SHA256 Credential=x"])
def test_a_request_not_signed_in_sigv4s_form_is_refused(authorization: str | None) -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming(REQUEST, authorization=authorization))
    assert caught.value.kind is ErrorKind.UNAUTHORIZED


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming("not json"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the answer ---


def test_the_message_body() -> None:
    plan = plan_of({"text": "Hello!", "input": 11, "output": 3})
    response = CODEC.encode(plan)
    headers = dict(response.headers)
    assert response.status == 200
    assert headers["content-type"] == "application/json"
    assert uuid.UUID(headers["x-amzn-requestid"])
    assert headers["x-amzn-bedrock-invocation-latency"] == "5"
    assert json.loads(response.body) == {
        "id": f"msg_{plan.id}",
        "type": "message",
        "role": "assistant",
        "model": MODEL_ID,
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


def test_a_tool_use_block_and_its_stop_reason() -> None:
    plan = plan_of(
        {"text": "", "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}]}
    )
    body = json.loads(CODEC.encode(plan).body)
    assert body["content"] == [
        {
            "type": "tool_use",
            "id": f"toolu_{plan.blocks[0].id}",
            "name": "get_weather",
            "input": {"city": "Paris"},
        }
    ]
    assert body["stop_reason"] == "tool_use"


# --- the stream ---


def test_each_messages_event_is_one_chunk_holding_its_json() -> None:
    chunks = chunks_of({"text": "Hi there", "input": 25, "output": 5})
    assert [chunk["type"] for chunk in chunks] == [
        "message_start",
        "content_block_start",
        "ping",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert chunks[0]["message"]["content"] == []
    assert chunks[0]["message"]["usage"]["input_tokens"] == 25
    assert chunks[3]["delta"] == {"type": "text_delta", "text": "Hi t"}
    assert chunks[-2]["usage"] == {"output_tokens": 5}
    assert chunks[-1] == {"type": "message_stop"}


def test_tool_arguments_arrive_in_deltas() -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    chunks = chunks_of({"text": "", "tool_calls": [call]})
    assert chunks[1]["content_block"]["input"] == {}
    fragments = [
        chunk["delta"]["partial_json"] for chunk in chunks if chunk["type"] == "content_block_delta"
    ]
    assert "".join(fragments) == '{"city":"Paris"}'
    assert chunks[-2]["delta"]["stop_reason"] == "tool_use"


def test_the_frames_are_chunks_in_aws_event_stream_messages() -> None:
    plan = plan_of({"text": "ok"}, STREAM_PATH)
    frames = asyncio.run(collect(CODEC.stream(plan)))
    from botocore.eventstream import EventStreamBuffer

    buffer = EventStreamBuffer()
    buffer.add_data(b"".join(frames))
    messages = list(buffer)
    assert {message.headers[":event-type"] for message in messages} == {"chunk"}
    first = json.loads(base64.b64decode(json.loads(messages[0].payload)["bytes"]))
    assert first["type"] == "message_start"
    headers = dict(CODEC.stream_headers(plan))
    assert headers["content-type"] == "application/vnd.amazon.eventstream"
    assert uuid.UUID(headers["x-amzn-requestid"])


def test_the_in_stream_error_is_a_chunk_holding_the_error_event() -> None:
    frame = CODEC.stream_error(plan_of({}), ErrorKind.OVERLOADED, 3)
    [(name, data)] = samples.aws_events_of(frame)
    assert name == "error"
    assert data == {
        "type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"},
    }


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "exception_type"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "ValidationException"),
        (ErrorKind.UNAUTHORIZED, 403, "AccessDeniedException"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "ValidationException"),
        (ErrorKind.RATE_LIMIT, 429, "ThrottlingException"),
        (ErrorKind.SERVER_ERROR, 500, "InternalServerException"),
        (ErrorKind.OVERLOADED, 503, "ServiceUnavailableException"),
    ],
)
def test_errors_in_the_services_format(kind: ErrorKind, status: int, exception_type: str) -> None:
    response = CODEC.error(kind)
    headers = dict(response.headers)
    assert response.status == status
    assert headers["x-amzn-errortype"] == exception_type
    assert list(json.loads(response.body)) == ["message"]
