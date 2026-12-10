"""bedrock_converse.codec: Converse, read and written, without a server."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_converse.codec import BedrockConverseCodec
from stuntllm.tests import samples
from stuntllm.tests.helpers import collect, counter

CODEC = BedrockConverseCodec()
MODEL_ID = "anthropic.claude-test-v1:0"
PATH = "/model/{modelId}/converse"
STREAM_PATH = "/model/{modelId}/converse-stream"
COUNT_PATH = "/model/{modelId}/count-tokens"
OPERATIONS = {PATH: "converse", STREAM_PATH: "converse_stream", COUNT_PATH: "count_tokens"}
SIGV4 = (
    "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
    "SignedHeaders=content-type;host;x-amz-date, Signature=" + "a1" * 32
)
REQUEST = {"messages": [{"role": "user", "content": [{"text": "hello"}]}]}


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


def plan_of(directive: dict[str, Any], **request: Any) -> Any:
    route = CODEC.routes()[0]
    body = {**REQUEST, **request}
    incoming = IncomingRequest(
        "POST",
        route.path,
        route.operation,
        {"modelId": MODEL_ID},
        (),
        (("authorization", SIGV4),),
        json.dumps(body).encode(),
    )
    description = CODEC.parse(incoming)
    from stuntllm.core.directives import Channel, Resolved, parse_directive
    from stuntllm.core.plan import build_plan

    resolved = Resolved(parse_directive(directive), Channel.BODY if directive else None)
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_of(directive, **request)).body)


def events_of(directive: dict[str, Any], **request: Any) -> list[tuple[str, dict[str, Any]]]:
    route = CODEC.routes()[1]
    incoming = IncomingRequest(
        "POST",
        route.path,
        route.operation,
        {"modelId": MODEL_ID},
        (),
        (("authorization", SIGV4),),
        json.dumps({**REQUEST, **request}).encode(),
    )
    description = CODEC.parse(incoming)
    from stuntllm.core.directives import Channel, Resolved, parse_directive
    from stuntllm.core.plan import build_plan

    resolved = Resolved(parse_directive(directive), Channel.BODY)
    plan = build_plan(
        resolved.directive, description, channel=Channel.BODY, token=counter(), now=1_700_000_000
    )
    frames = asyncio.run(collect(CODEC.stream(plan)))
    return [(name, data) for name, data in samples.aws_events_of(b"".join(frames))]


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/model/{modelId}/converse", "converse"),
        Route("POST", "/model/{modelId}/converse-stream", "converse_stream"),
        Route("POST", "/model/{modelId}/count-tokens", "count_tokens"),
    )


def test_parse_reads_the_request() -> None:
    body = {
        **REQUEST,
        "requestMetadata": {"case": "x"},
        "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    }
    description = CODEC.parse(incoming(body))
    assert isinstance(description, RequestDescription)
    assert (description.protocol, description.operation, description.model) == (
        "bedrock_converse",
        "converse",
        MODEL_ID,
    )
    assert description.stream is False
    assert (description.reasoning.enabled, description.body_markers) == (
        True,
        (REQUEST["messages"][-1]["content"], {"case": "x"}),
    )
    assert CODEC.parse(incoming(REQUEST, STREAM_PATH)).stream is True
    assert CODEC.parse(incoming(REQUEST)).reasoning.enabled is False


SIGNED_FOR_S3 = SIGV4.replace("/bedrock/aws4_request", "/s3/aws4_request")
BAD_AUTHORIZATIONS = [
    None,
    "",
    "Bearer sk-test",
    "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request",
    SIGNED_FOR_S3,
    SIGV4.replace("a1" * 32, "short"),
]


@pytest.mark.parametrize("authorization", BAD_AUTHORIZATIONS)
def test_a_request_not_signed_in_sigv4s_form_is_refused(authorization: str | None) -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming(REQUEST, authorization=authorization))
    assert caught.value.kind is ErrorKind.UNAUTHORIZED
    assert "SigV4" in caught.value.message


def test_the_signature_is_never_checked_only_the_form() -> None:
    forged = SIGV4.replace("a1" * 32, "b2" * 32)
    assert CODEC.parse(incoming(REQUEST, authorization=forged)).model == MODEL_ID


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming([1]))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the answer ---


def test_the_converse_response() -> None:
    plan = plan_of({"text": "Hello!", "input": 11, "output": 3})
    response = CODEC.encode(plan)
    assert response.status == 200
    headers = dict(response.headers)
    assert headers["content-type"] == "application/json"
    assert uuid.UUID(headers["x-amzn-requestid"])
    assert headers["x-amzn-bedrock-invocation-latency"] == "5"
    assert json.loads(response.body) == {
        "output": {"message": {"role": "assistant", "content": [{"text": "Hello!"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 11, "outputTokens": 3, "totalTokens": 14},
        "metrics": {"latencyMs": 5},
    }


def test_usage_reports_the_cache_only_when_there_was_one() -> None:
    usage = body_of({"input": 2095, "cache_read": 1024, "cache_write": 512, "output": 503})["usage"]
    assert usage == {
        "inputTokens": 2095,
        "outputTokens": 503,
        "totalTokens": 2598,
        "cacheReadInputTokens": 1024,
        "cacheWriteInputTokens": 512,
    }
    assert body_of({})["usage"] == {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}


def test_a_tool_use_block_and_its_stop_reason() -> None:
    plan = plan_of(
        {"text": "", "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}]}
    )
    block = plan.blocks[0]
    body = json.loads(CODEC.encode(plan).body)
    assert body["output"]["message"]["content"] == [
        {
            "toolUse": {
                "toolUseId": f"toolu_{block.id}",
                "name": "get_weather",
                "input": {"city": "Paris"},
            }
        }
    ]
    assert body["stopReason"] == "tool_use"


def test_reasoning_is_a_signed_block_when_the_request_enabled_thinking() -> None:
    fields = {
        "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    }
    content = body_of({"thinking": "Let me think.", "text": "Sure!"}, **fields)["output"][
        "message"
    ]["content"]
    assert [next(iter(block)) for block in content] == ["reasoningContent", "text"]
    reasoning = content[0]["reasoningContent"]["reasoningText"]
    assert reasoning["text"] == "Let me think."
    assert reasoning["signature"].startswith("stuntllm1.")
    plain = body_of({"thinking": "Let me think.", "text": "Sure!"})["output"]["message"]["content"]
    assert plain == [{"text": "Sure!"}]


def test_a_content_filter_is_a_stop_reason_with_no_content() -> None:
    body = body_of({"text": "No", "fault": "content_filter"})
    assert (body["stopReason"], body["output"]["message"]["content"]) == ("content_filtered", [])


def test_count_tokens_reads_the_input_of_either_api() -> None:
    counted = CODEC.parse(
        incoming({"input": {"converse": {"messages": REQUEST["messages"]}}}, COUNT_PATH)
    )
    assert counted.operation == "count_tokens"
    assert counted.body_markers[0] == REQUEST["messages"][-1]["content"]
    plan = plan_of({"input": 21})
    plan = plan.model_copy(
        update={"request": plan.request.model_copy(update={"operation": "count_tokens"})}
    )
    headers = dict(CODEC.encode(plan).headers)
    assert json.loads(CODEC.encode(plan).body) == {"inputTokens": 21}
    assert headers["content-type"] == "application/json"


# --- the stream ---


def test_events_in_order_decoded_by_botocore() -> None:
    events = events_of({"text": "Hi there", "input": 16, "output": 33})
    assert [name for name, _ in events] == [
        "messageStart",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    ]
    assert events[0][1] == {"role": "assistant"}
    assert events[1][1] == {"contentBlockIndex": 0}
    assert events[2][1] == {"contentBlockIndex": 0, "delta": {"text": "Hi t"}}
    assert events[4][1] == {"contentBlockIndex": 0}
    assert events[5][1] == {"stopReason": "end_turn"}
    assert events[6][1] == {
        "usage": {"inputTokens": 16, "outputTokens": 33, "totalTokens": 49},
        "metrics": {"latencyMs": 5},
    }


def test_tool_arguments_arrive_in_deltas() -> None:
    events = events_of(
        {"text": "", "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}]}
    )
    start = events[1][1]["start"]
    assert start["toolUse"]["name"] == "get_weather"
    assert start["toolUse"]["toolUseId"].startswith("toolu_")
    fragments = [
        data["delta"]["toolUse"]["input"] for name, data in events if name == "contentBlockDelta"
    ]
    assert "".join(fragments) == '{"city":"Paris"}'
    assert all(len(fragment) <= 4 for fragment in fragments)
    assert events[-2][1] == {"stopReason": "tool_use"}


def test_reasoning_arrives_as_text_then_signature() -> None:
    fields = {
        "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    }
    events = events_of({"thinking": "Hmm", "text": "ok"}, **fields)
    reasoning = [
        data["delta"]["reasoningContent"]
        for name, data in events
        if name == "contentBlockDelta" and "reasoningContent" in data["delta"]
    ]
    assert reasoning[0] == {"text": "Hmm"}
    assert set(reasoning[1]) == {"signature"}
    assert reasoning[1]["signature"].startswith("stuntllm1.")


def test_the_frames_are_aws_event_stream_messages() -> None:
    plan = plan_of({"text": "ok"})
    frames = asyncio.run(collect(CODEC.stream(plan)))
    from botocore.eventstream import EventStreamBuffer

    buffer = EventStreamBuffer()
    buffer.add_data(b"".join(frames))
    messages = list(buffer)
    assert [message.headers[":event-type"] for message in messages] == [
        "messageStart",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    ]
    assert all(message.headers[":message-type"] == "event" for message in messages)
    assert all(message.headers[":content-type"] == "application/json" for message in messages)
    headers = dict(CODEC.stream_headers(plan))
    assert headers["content-type"] == "application/vnd.amazon.eventstream"
    assert uuid.UUID(headers["x-amzn-requestid"])


def test_the_in_stream_error_is_an_exception_message() -> None:
    plan = plan_of({})
    frame = CODEC.stream_error(plan, ErrorKind.OVERLOADED, 3)
    [(name, payload)] = samples.aws_events_of(frame)
    # An event stream names an exception by its member in the output, as the SDK reads it.
    assert name == "serviceUnavailableException"
    assert payload == {"message": "The service is temporarily unavailable. Please try again later."}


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
    assert uuid.UUID(headers["x-amzn-requestid"])
    assert list(json.loads(response.body)) == ["message"]


def test_an_error_may_carry_the_servers_own_text_and_retry_after() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, "input: invalid")
    assert json.loads(response.body) == {"message": "input: invalid"}
    assert dict(response.headers)["x-amzn-errortype"] == "ValidationException"
    limited = dict(CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7).headers)
    assert limited["retry-after"] == "7"
    assert "retry-after" not in dict(CODEC.error(ErrorKind.SERVER_ERROR).headers)
