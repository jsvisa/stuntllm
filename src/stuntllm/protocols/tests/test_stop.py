"""The `stop` key: an answer that says the request's output limit cut it.

Each protocol says it in its own word, checked in the vendor's SDK types (`openai`,
`anthropic`, `google-genai` and botocore's bedrock-runtime model) and read back here by that
SDK, whole and streamed. The key scripts the word alone: the content and the usage are the
directive's.
"""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest
from anthropic import Anthropic, AnthropicVertex
from openai import AzureOpenAI, OpenAI

from stuntllm.conftest import TEST_KEY
from stuntllm.protocols.openai_realtime.tests.test_conformance import answered, conversation

CUT = {"stop": "max_tokens", "text": "A reply that is", "input": 7, "output": 4}
TEXT = CUT["text"]


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive or CUT) + "]]"


def ask(content: str | None = None) -> list[dict[str, Any]]:
    return [{"role": "user", "content": content or f"hello {marker()}"}]


def check_chat(client: OpenAI, model: str) -> None:
    whole = client.chat.completions.create(model=model, messages=ask())
    assert whole.choices[0].finish_reason == "length"
    assert (whole.choices[0].message.content, whole.usage.completion_tokens) == (TEXT, 4)
    chunks = list(
        client.chat.completions.create(
            model=model, messages=ask(), stream=True, stream_options={"include_usage": True}
        )
    )
    reasons = [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices]
    assert [reason for reason in reasons if reason] == ["length"]
    assert chunks[-1].usage.completion_tokens == 4


def check_responses(client: OpenAI) -> None:
    whole = client.responses.create(model="gpt-test", input=f"hello {marker()}")
    assert (whole.status, whole.incomplete_details.reason) == ("incomplete", "max_output_tokens")
    assert (whole.output_text, whole.usage.output_tokens) == (TEXT, 4)
    events = list(client.responses.create(model="gpt-test", input=marker(), stream=True))
    assert events[-1].type == "response.incomplete"
    assert "response.completed" not in [event.type for event in events]
    last = events[-1].response
    assert (last.status, last.incomplete_details.reason) == ("incomplete", "max_output_tokens")
    assert last.usage.output_tokens == 4


def test_chat_completions_and_the_compatible_providers(
    openai_client: OpenAI, server_url: str
) -> None:
    check_chat(openai_client, "gpt-test")
    with OpenAI(base_url=f"{server_url}/deepseek", api_key=TEST_KEY, max_retries=0) as deepseek:
        check_chat(deepseek, "deepseek-chat")


def test_responses(openai_client: OpenAI) -> None:
    check_responses(openai_client)


def test_azure_chat_and_responses(server_url: str) -> None:
    with AzureOpenAI(
        azure_endpoint=server_url,
        api_key=TEST_KEY,
        api_version="2025-04-01-preview",
        max_retries=0,
    ) as azure:
        check_chat(azure, "gpt-test")
        check_responses(azure)


def check_messages(client: Anthropic) -> None:
    whole = client.messages.create(model="claude-test", max_tokens=100, messages=ask())
    assert (whole.stop_reason, whole.stop_sequence) == ("max_tokens", None)
    assert (whole.content[0].text, whole.usage.output_tokens) == (TEXT, 4)
    with client.messages.stream(model="claude-test", max_tokens=100, messages=ask()) as stream:
        final = stream.get_final_message()
    assert (final.stop_reason, final.usage.output_tokens) == ("max_tokens", 4)


def test_anthropic_messages(anthropic_client: Anthropic) -> None:
    check_messages(anthropic_client)


def test_claude_on_vertex_ai(server_url: str) -> None:
    client = AnthropicVertex(
        base_url=f"{server_url}/v1",
        project_id="stuntllm-tests",
        region="us-central1",
        access_token=TEST_KEY,
        max_retries=0,
    )
    with client:
        check_messages(client)


def test_bedrock_converse_and_invoke(bedrock: Any) -> None:
    messages = [{"role": "user", "content": [{"text": f"hello {marker()}"}]}]
    whole = bedrock.converse(modelId="anthropic.claude-test-v1:0", messages=messages)
    assert (whole["stopReason"], whole["usage"]["outputTokens"]) == ("max_tokens", 4)
    events = list(
        bedrock.converse_stream(modelId="anthropic.claude-test-v1:0", messages=messages)["stream"]
    )
    stops = [event["messageStop"] for event in events if "messageStop" in event]
    assert stops == [{"stopReason": "max_tokens"}]

    body = json.dumps(
        {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 100, "messages": ask()}
    )
    answer = json.loads(
        bedrock.invoke_model(modelId="anthropic.claude-test-v1:0", body=body)["body"].read()
    )
    assert (answer["stop_reason"], answer["usage"]["output_tokens"]) == ("max_tokens", 4)
    stream = bedrock.invoke_model_with_response_stream(
        modelId="anthropic.claude-test-v1:0", body=body
    )["body"]
    deltas = [json.loads(event["chunk"]["bytes"]) for event in stream]
    assert [d["delta"]["stop_reason"] for d in deltas if d["type"] == "message_delta"] == [
        "max_tokens"
    ]


@pytest.mark.parametrize("client_name", ["gemini_client", "vertex_client"])
def test_gemini_and_vertex_ai(client_name: str, request: pytest.FixtureRequest) -> None:
    from google.genai.types import FinishReason

    client = request.getfixturevalue(client_name)
    contents = f"hello {marker()}"
    whole = client.models.generate_content(model="gemini-test", contents=contents)
    assert whole.candidates[0].finish_reason is FinishReason.MAX_TOKENS
    assert (whole.text, whole.usage_metadata.candidates_token_count) == (TEXT, 4)
    chunks = list(client.models.generate_content_stream(model="gemini-test", contents=contents))
    assert chunks[-1].candidates[0].finish_reason is FinishReason.MAX_TOKENS
    assert chunks[-1].usage_metadata.candidates_token_count == 4


def test_a_realtime_response(openai_client: OpenAI) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(response={"instructions": marker()})
        done = answered(connection)[-1].response
    assert done.status == "incomplete"
    assert (done.status_details.type, done.status_details.reason) == (
        "incomplete",
        "max_output_tokens",
    )
    assert done.usage.output_tokens == 4


def test_a_message_batch(anthropic_client: Anthropic) -> None:
    params = {"model": "claude-test", "max_tokens": 100, "messages": ask()}
    batch = anthropic_client.messages.batches.create(
        requests=[{"custom_id": "a", "params": params}]
    )
    anthropic_client.messages.batches.retrieve(batch.id)
    (line,) = list(anthropic_client.messages.batches.results(batch.id))
    assert line.result.message.stop_reason == "max_tokens"


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/v1/chat/completions", {"messages": ask()}),
        ("/v1/responses", {"input": f"hello {marker()}"}),
    ],
)
def test_an_openai_batch(openai_client: OpenAI, endpoint: str, body: dict[str, Any]) -> None:
    line = {
        "custom_id": "a",
        "method": "POST",
        "url": endpoint,
        "body": {"model": "gpt-test", **body},
    }
    file = openai_client.files.create(
        file=("batch.jsonl", io.BytesIO(json.dumps(line).encode()), "application/jsonl"),
        purpose="batch",
    )
    batch = openai_client.batches.create(
        input_file_id=file.id, endpoint=endpoint, completion_window="24h"
    )
    done = openai_client.batches.retrieve(batch.id)
    written = json.loads(openai_client.files.content(done.output_file_id).text)
    answer = written["response"]["body"]
    if endpoint == "/v1/responses":
        assert answer["status"] == "incomplete"
        assert answer["incomplete_details"] == {"reason": "max_output_tokens"}
    else:
        assert answer["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("channel", ["query", "header"])
def test_the_url_and_the_header_say_it_too(http: httpx.Client, channel: str) -> None:
    where: dict[str, Any] = (
        {"params": {"stuntllm": "stop=max_tokens"}}
        if channel == "query"
        else {"headers": {"x-stuntllm": "stop=max_tokens"}}
    )
    body = {"model": "gpt-test", "messages": ask("hello")}
    answer = http.post("/v1/chat/completions", json=body, **where)
    assert answer.json()["choices"][0]["finish_reason"] == "length"


def test_an_unknown_value_is_refused(http: httpx.Client) -> None:
    body = {"model": "gpt-test", "messages": ask(marker(stop="length"))}
    answer = http.post("/v1/chat/completions", json=body)
    assert answer.status_code == 400
    assert "stop" in answer.json()["error"]["message"]


def test_the_bare_mock_ignores_the_limit(openai_client: OpenAI) -> None:
    for content in ("hello", f"hello {marker(output=1000)}"):
        answer = openai_client.chat.completions.create(
            model="gpt-test", messages=ask(content), max_completion_tokens=100
        )
        assert answer.choices[0].finish_reason == "stop"
