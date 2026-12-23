"""boto3 as the client: an answer is right only if the AWS SDK parses it."""

from __future__ import annotations

import json
from typing import Any

import botocore.exceptions
import httpx
import pytest
from urllib3.exceptions import ProtocolError

MODEL_ID = "anthropic.claude-test-v1:0"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def body(**directive: Any) -> bytes:
    """An InvokeModel body: Anthropic's Messages request as JSON bytes."""
    return json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": f"hello {marker(**directive)}"}],
        }
    ).encode()


def events_of(response: dict[str, Any]) -> list[dict[str, Any]]:
    """The Messages events of a response stream, decoded from their chunks."""
    return [json.loads(event["chunk"]["bytes"]) for event in response["body"]]


def test_invoke_model(bedrock: Any) -> None:
    response = bedrock.invoke_model(modelId=MODEL_ID, body=body())
    message = json.loads(response["body"].read())
    assert message["type"] == "message"
    assert message["role"] == "assistant"
    assert message["model"] == MODEL_ID
    assert message["id"].startswith("msg_")
    assert message["content"] == [{"type": "text", "text": "ok"}]
    assert message["stop_reason"] == "end_turn"
    assert response["contentType"] == "application/json"


def test_every_usage_field(bedrock: Any) -> None:
    directive = {"input": 1000, "output": 200, "cache_read": 300, "cache_write": 400}
    usage = json.loads(
        bedrock.invoke_model(modelId=MODEL_ID, body=body(**directive))["body"].read()
    )["usage"]
    assert usage == {
        "input_tokens": 1000,
        "cache_creation_input_tokens": 400,
        "cache_read_input_tokens": 300,
        "output_tokens": 200,
    }


def test_tool_use(bedrock: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris", "days": 3}}
    message = json.loads(
        bedrock.invoke_model(modelId=MODEL_ID, body=body(text="", tool_calls=[call]))["body"].read()
    )
    assert message["stop_reason"] == "tool_use"
    tool_use = message["content"][0]
    assert tool_use["type"] == "tool_use"
    assert tool_use["id"].startswith("toolu_")
    assert (tool_use["name"], tool_use["input"]) == ("get_weather", {"city": "Paris", "days": 3})


def test_thinking_only_when_the_request_enabled_it(bedrock: Any) -> None:
    asked = {"thinking": "first the weather", "text": "calling"}
    plain = json.loads(bedrock.invoke_model(modelId=MODEL_ID, body=body(**asked))["body"].read())
    assert [block["type"] for block in plain["content"]] == ["text"]
    enabled = json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": f"hello {marker(**asked)}"}],
        }
    ).encode()
    message = json.loads(bedrock.invoke_model(modelId=MODEL_ID, body=enabled)["body"].read())
    assert [block["type"] for block in message["content"]] == ["thinking", "text"]
    assert message["content"][0]["thinking"] == "first the weather"
    assert message["content"][0]["signature"]


def test_invoke_model_with_response_stream(bedrock: Any) -> None:
    response = bedrock.invoke_model_with_response_stream(
        modelId=MODEL_ID, body=body(text="Hi there", input=7, output=2)
    )
    assert response["contentType"] == "application/vnd.amazon.eventstream"
    events = events_of(response)
    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "ping",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    text = "".join(
        event["delta"]["text"] for event in events if event["type"] == "content_block_delta"
    )
    assert text == "Hi there"
    assert events[0]["message"]["usage"]["input_tokens"] == 7
    assert events[-2]["usage"]["output_tokens"] == 2
    assert events[-2]["delta"]["stop_reason"] == "end_turn"


def test_stream_tool_arguments_arrive_split(bedrock: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    response = bedrock.invoke_model_with_response_stream(
        modelId=MODEL_ID, body=body(text="", tool_calls=[call])
    )
    events = events_of(response)
    fragments = [
        event["delta"]["partial_json"] for event in events if event["type"] == "content_block_delta"
    ]
    assert len(fragments) > 1
    assert json.loads("".join(fragments)) == {"city": "Paris"}
    assert events[-2]["delta"]["stop_reason"] == "tool_use"


def test_rate_limit(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.invoke_model(modelId=MODEL_ID, body=body(fault="429"))
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ThrottlingException",
        429,
    )


def test_overloaded(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.invoke_model(modelId=MODEL_ID, body=body(fault="529"))
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ServiceUnavailableException",
        503,
    )


def test_context_too_long(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.invoke_model(modelId=MODEL_ID, body=body(fault="context_too_long"))
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ValidationException",
        400,
    )


def test_a_request_without_a_sigv4_header_is_refused(http: httpx.Client) -> None:
    response = http.post(
        "/model/anthropic.claude-test-v1:0/invoke",
        json={"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 403
    assert response.headers["x-amzn-errortype"] == "AccessDeniedException"
    assert "SigV4" in response.json()["message"]


def test_reset_is_a_connection_error(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.BotoCoreError):
        bedrock.invoke_model(modelId=MODEL_ID, body=body(fault="reset"))


def test_a_cut_stream_ends_before_its_last_event(bedrock: Any) -> None:
    seen: list[str] = []

    def read() -> None:
        response = bedrock.invoke_model_with_response_stream(
            modelId=MODEL_ID, body=body(text="abcdefghijkl", fault="cut")
        )
        seen.extend(event["type"] for event in events_of(response))

    # The connection drops in the middle of a chunked body. The SDK reads in blocks, so it may
    # hand back nothing at all before reporting the broken read.
    with pytest.raises((botocore.exceptions.BotoCoreError, ProtocolError)):
        read()
    assert "message_stop" not in seen


def test_midstream_ends_the_stream_with_the_error_event(bedrock: Any) -> None:
    response = bedrock.invoke_model_with_response_stream(
        modelId=MODEL_ID, body=body(text="abcdefghijkl", fault="midstream")
    )
    events = events_of(response)
    assert events[-1]["type"] == "error"
    assert events[-1]["error"]["type"] == "overloaded_error"
    assert "message_stop" not in [event["type"] for event in events]


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-runtime",
        endpoint_url=f"{server_url}/gw/dep-a",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        config=Config(retries={"max_attempts": 0}, connect_timeout=5, read_timeout=20),
    )
    try:
        client.invoke_model(modelId=MODEL_ID, body=body(tag="labelled"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["status"]) == (
        "gw/dep-a",
        "bedrock_invoke",
        200,
    )
