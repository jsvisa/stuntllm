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


def ask(**directive: Any) -> dict[str, Any]:
    return {"role": "user", "content": [{"text": f"hello {marker(**directive)}"}]}


def types_of(stream: Any) -> list[str]:
    return [next(iter(event)) for event in stream]


def test_converse(bedrock: Any) -> None:
    response = bedrock.converse(modelId=MODEL_ID, messages=[ask()])
    assert response["output"]["message"]["role"] == "assistant"
    assert response["output"]["message"]["content"] == [{"text": "ok"}]
    assert response["stopReason"] == "end_turn"
    assert "x-amzn-requestid" in response["ResponseMetadata"]["HTTPHeaders"]


def test_every_usage_field(bedrock: Any) -> None:
    directive = {"input": 1000, "output": 200, "cache_read": 300, "cache_write": 400}
    usage = bedrock.converse(modelId=MODEL_ID, messages=[ask(**directive)])["usage"]
    assert usage["inputTokens"] == 1000
    assert usage["outputTokens"] == 200
    assert usage["totalTokens"] == 1200
    assert usage["cacheReadInputTokens"] == 300
    assert usage["cacheWriteInputTokens"] == 400


def test_tool_use(bedrock: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris", "days": 3}}
    response = bedrock.converse(modelId=MODEL_ID, messages=[ask(text="", tool_calls=[call])])
    assert response["stopReason"] == "tool_use"
    tool = response["output"]["message"]["content"][0]["toolUse"]
    assert tool["name"] == "get_weather"
    assert tool["toolUseId"].startswith("toolu_")
    assert tool["input"] == {"city": "Paris", "days": 3}


def test_reasoning(bedrock: Any) -> None:
    fields = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    response = bedrock.converse(
        modelId=MODEL_ID,
        messages=[ask(thinking="first the weather", text="calling")],
        additionalModelRequestFields=fields,
    )
    content = response["output"]["message"]["content"]
    assert [next(iter(block)) for block in content] == ["reasoningContent", "text"]
    reasoning = content[0]["reasoningContent"]["reasoningText"]
    assert reasoning["text"] == "first the weather"
    assert reasoning["signature"]


def test_converse_stream(bedrock: Any) -> None:
    stream = bedrock.converse_stream(
        modelId=MODEL_ID, messages=[ask(text="Hi there", input=7, output=2)]
    )["stream"]
    events = list(stream)
    assert [next(iter(event)) for event in events] == [
        "messageStart",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    ]
    text = "".join(
        event["contentBlockDelta"]["delta"]["text"]
        for event in events
        if "contentBlockDelta" in event
    )
    assert text == "Hi there"
    assert events[-1]["metadata"]["usage"]["inputTokens"] == 7
    assert events[-2]["messageStop"]["stopReason"] == "end_turn"


def test_converse_stream_tool_arguments_arrive_split(bedrock: Any) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    stream = bedrock.converse_stream(modelId=MODEL_ID, messages=[ask(text="", tool_calls=[call])])[
        "stream"
    ]
    events = list(stream)
    start = events[1]["contentBlockStart"]["start"]["toolUse"]
    assert (start["name"], start["toolUseId"].startswith("toolu_")) == ("get_weather", True)
    pieces = [
        event["contentBlockDelta"]["delta"]["toolUse"]["input"]
        for event in events
        if "contentBlockDelta" in event
    ]
    assert len(pieces) > 1
    assert json.loads("".join(pieces)) == {"city": "Paris"}


def test_count_tokens(bedrock: Any) -> None:
    counted = bedrock.count_tokens(
        modelId=MODEL_ID, input={"converse": {"messages": [ask(input=21)]}}
    )
    assert counted["inputTokens"] == 21


def test_rate_limit(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.converse(modelId=MODEL_ID, messages=[ask(fault="429")])
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ThrottlingException",
        429,
    )


def test_overloaded(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.converse(modelId=MODEL_ID, messages=[ask(fault="529")])
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ServiceUnavailableException",
        503,
    )


def test_server_error(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.converse(modelId=MODEL_ID, messages=[ask(fault="500")])
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "InternalServerException",
        500,
    )


def test_context_too_long(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.converse(modelId=MODEL_ID, messages=[ask(fault="context_too_long")])
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ValidationException",
        400,
    )
    assert "too long" in error["Error"]["Message"]


def test_content_filter(bedrock: Any) -> None:
    response = bedrock.converse(modelId=MODEL_ID, messages=[ask(text="No", fault="content_filter")])
    assert response["stopReason"] == "content_filtered"
    assert response["output"]["message"]["content"] == []


def test_a_request_without_a_sigv4_header_is_refused(http: httpx.Client) -> None:
    for headers in ({}, {"Authorization": "Bearer sk-test"}):
        response = http.post(
            "/model/anthropic.claude-test-v1:0/converse",
            json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            headers=headers,
        )
        assert response.status_code == 403
        assert response.headers["x-amzn-errortype"] == "AccessDeniedException"
        assert "SigV4" in response.json()["message"]


def test_a_retry_succeeds_once_the_fault_is_spent(server_url: str) -> None:
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-runtime",
        endpoint_url=server_url,
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        config=Config(
            retries={"max_attempts": 2, "mode": "standard"}, connect_timeout=5, read_timeout=20
        ),
    )
    try:
        response = client.converse(
            modelId=MODEL_ID, messages=[ask(fault="500", fail_times=1, tag="retry")]
        )
    finally:
        client.close()
    assert response["stopReason"] == "end_turn"


def test_reset_is_a_connection_error(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.BotoCoreError):
        bedrock.converse(modelId=MODEL_ID, messages=[ask(fault="reset")])


def test_a_cut_stream_ends_without_its_metadata(bedrock: Any) -> None:
    seen: list[str] = []

    def read() -> None:
        stream = bedrock.converse_stream(
            modelId=MODEL_ID, messages=[ask(text="abcdefghijkl", fault="cut")]
        )["stream"]
        seen.extend(next(iter(event)) for event in stream)

    # The connection drops in the middle of a chunked body: the SDK reports a broken read.
    with pytest.raises((botocore.exceptions.BotoCoreError, ProtocolError)):
        read()
    assert "metadata" not in seen


def test_midstream_raises_the_services_exception(bedrock: Any) -> None:
    stream = bedrock.converse_stream(
        modelId=MODEL_ID, messages=[ask(text="abcdefghijkl", fault="midstream")]
    )["stream"]
    try:
        with pytest.raises(botocore.exceptions.EventStreamError) as caught:
            list(stream)
    finally:
        # The error ends the reading and leaves the stream open: its connection is let go only
        # when the stream is closed.
        stream.close()
    assert "serviceUnavailableException" in str(caught.value)
    assert "temporarily unavailable" in str(caught.value)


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
        client.converse(modelId=MODEL_ID, messages=[ask(tag="labelled")])
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["status"]) == (
        "gw/dep-a",
        "bedrock_converse",
        200,
    )
