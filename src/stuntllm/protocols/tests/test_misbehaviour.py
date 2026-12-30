"""A model that misbehaves inside a well-formed envelope, and the words of an error: a tool
call's raw `arguments` and explicit `id`, and `error_message`, read back by the vendors' SDKs.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import anthropic
import botocore.exceptions
import httpx
import openai
import pytest
from anthropic import Anthropic, AnthropicVertex
from openai import AzureOpenAI, OpenAI

from stuntllm.conftest import TEST_KEY
from stuntllm.protocols.openai_realtime.tests.test_conformance import answered, conversation
from stuntllm.testing import Running, running

BROKEN = '{"city": "Par'
"""Arguments cut in the middle of a string."""
SPACED = '{ "city" : "Paris",\n"note":"é]]"}'
"""Arguments that are an object, spaced as no encoder of the mock spaces one."""
BOTH = [
    {"name": "f", "id": "call_1", "arguments": BROKEN},
    {"name": "g", "id": "call_1", "arguments": SPACED},
]
MODEL_ID = "anthropic.claude-test-v1:0"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def calls(*made: dict[str, Any]) -> str:
    return marker(text="", tool_calls=list(made or BOTH))


def ask(content: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": content}]


def check_chat(client: OpenAI, model: str) -> None:
    whole = client.chat.completions.create(model=model, messages=ask(calls()))
    made = whole.choices[0].message.tool_calls
    assert [(c.id, c.function.name, c.function.arguments) for c in made] == [
        ("call_1", "f", BROKEN),
        ("call_1", "g", SPACED),
    ]
    ids: dict[int, str] = {}
    arguments: dict[int, str] = {}
    for chunk in client.chat.completions.create(model=model, messages=ask(calls()), stream=True):
        for delta in chunk.choices[0].delta.tool_calls or []:
            if delta.id is not None:
                ids[delta.index] = delta.id
            arguments[delta.index] = arguments.get(delta.index, "") + delta.function.arguments
    assert ids == {0: "call_1", 1: "call_1"}
    assert arguments == {0: BROKEN, 1: SPACED}


def check_responses(client: OpenAI) -> None:
    whole = client.responses.create(model="gpt-test", input=calls())
    assert [(i.call_id, i.arguments) for i in whole.output] == [
        ("call_1", BROKEN),
        ("call_1", SPACED),
    ]
    assert whole.output[0].id != whole.output[1].id
    events = list(client.responses.create(model="gpt-test", input=calls(), stream=True))
    for index, expected in enumerate((BROKEN, SPACED)):
        deltas = [
            e.delta
            for e in events
            if e.type == "response.function_call_arguments.delta" and e.output_index == index
        ]
        assert len(deltas) > 1
        assert "".join(deltas) == expected
    done = [e.arguments for e in events if e.type == "response.function_call_arguments.done"]
    assert done == [BROKEN, SPACED]


def test_chat_completions_and_the_compatible_providers(
    openai_client: OpenAI, server_url: str
) -> None:
    check_chat(openai_client, "gpt-test")
    with OpenAI(base_url=f"{server_url}/deepseek", api_key=TEST_KEY, max_retries=0) as deepseek:
        check_chat(deepseek, "deepseek-chat")


def test_responses(openai_client: OpenAI) -> None:
    check_responses(openai_client)


def test_azure(server_url: str) -> None:
    with AzureOpenAI(
        azure_endpoint=server_url,
        api_key=TEST_KEY,
        api_version="2025-04-01-preview",
        max_retries=0,
    ) as azure:
        check_chat(azure, "gpt-test")
        check_responses(azure)


def test_realtime(openai_client: OpenAI) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(response={"instructions": calls()})
        events = answered(connection)
    done = events[-1].response
    assert [(i.call_id, i.arguments) for i in done.output] == [
        ("call_1", BROKEN),
        ("call_1", SPACED),
    ]
    assert done.output[0].id != done.output[1].id
    sent = [e for e in events if e.type == "response.function_call_arguments.delta"]
    assert "".join(e.delta for e in sent if e.output_index == 0) == BROKEN


def test_a_cut_in_the_middle_of_a_call(openai_client: OpenAI) -> None:
    content = marker(
        text="", stop="max_tokens", tool_calls=[{"name": "f", "arguments": '{"city": '}]
    )
    choice = openai_client.chat.completions.create(model="gpt-test", messages=ask(content)).choices[
        0
    ]
    assert choice.finish_reason == "length"
    assert choice.message.tool_calls[0].function.arguments == '{"city": '
    assert choice.message.tool_calls[0].id.startswith("call_")


def test_an_id_alone_and_a_blocks_list(openai_client: OpenAI) -> None:
    content = marker(blocks=[{"type": "tool_call", "name": "f", "id": "x", "input": {"a": 1}}])
    answer = openai_client.chat.completions.create(model="gpt-test", messages=ask(content))
    (call,) = answer.choices[0].message.tool_calls
    assert (call.id, call.function.arguments) == ("x", '{"a":1}')


def raw_fragments(client: Anthropic) -> None:
    events = list(
        client.messages.create(
            model="claude-test", max_tokens=100, messages=ask(calls()), stream=True
        )
    )
    ids = [e.content_block.id for e in events if e.type == "content_block_start"]
    assert ids == ["call_1", "call_1"]
    for index, expected in enumerate((BROKEN, SPACED)):
        deltas = [
            e.delta.partial_json
            for e in events
            if e.type == "content_block_delta" and e.index == index
        ]
        assert len(deltas) > 1
        assert "".join(deltas) == expected


def objects(client: Anthropic) -> None:
    content = calls({"name": "g", "id": "call_1", "arguments": SPACED})
    answer = client.messages.create(model="claude-test", max_tokens=100, messages=ask(content))
    (block,) = answer.content
    assert (block.id, block.input) == ("call_1", json.loads(SPACED))
    with pytest.raises(anthropic.BadRequestError) as refused:
        client.messages.create(model="claude-test", max_tokens=100, messages=ask(calls()))
    assert "tool_calls.0.arguments: " in refused.value.body["error"]["message"]


def test_anthropic_messages(anthropic_client: Anthropic) -> None:
    raw_fragments(anthropic_client)
    objects(anthropic_client)


def test_claude_on_vertex_ai(server_url: str) -> None:
    with AnthropicVertex(
        base_url=f"{server_url}/v1",
        project_id="stuntllm-tests",
        region="us-central1",
        access_token=TEST_KEY,
        max_retries=0,
    ) as client:
        raw_fragments(client)
        objects(client)


def test_bedrock_converse(bedrock: Any) -> None:
    def said(*made: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"role": "user", "content": [{"text": calls(*made)}]}]

    events = list(bedrock.converse_stream(modelId=MODEL_ID, messages=said())["stream"])
    starts = [e["contentBlockStart"] for e in events if "contentBlockStart" in e]
    assert [s["start"]["toolUse"]["toolUseId"] for s in starts] == ["call_1", "call_1"]
    for index, expected in enumerate((BROKEN, SPACED)):
        deltas = [
            e["contentBlockDelta"]["delta"]["toolUse"]["input"]
            for e in events
            if "contentBlockDelta" in e and e["contentBlockDelta"]["contentBlockIndex"] == index
        ]
        assert "".join(deltas) == expected

    made = {"name": "g", "id": "call_1", "arguments": SPACED}
    answer = bedrock.converse(modelId=MODEL_ID, messages=said(made))
    (block,) = answer["output"]["message"]["content"]
    assert block["toolUse"]["toolUseId"] == "call_1"
    assert block["toolUse"]["input"] == json.loads(SPACED)
    with pytest.raises(botocore.exceptions.ClientError) as refused:
        bedrock.converse(modelId=MODEL_ID, messages=said())
    assert refused.value.response["Error"]["Code"] == "ValidationException"
    assert "tool_calls.0.arguments: " in refused.value.response["Error"]["Message"]


def test_bedrock_invoke(bedrock: Any) -> None:
    def body(*made: dict[str, Any]) -> str:
        return json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 100,
                "messages": ask(calls(*made)),
            }
        )

    stream = bedrock.invoke_model_with_response_stream(modelId=MODEL_ID, body=body())["body"]
    events = [json.loads(event["chunk"]["bytes"]) for event in stream]
    deltas = [
        e["delta"]["partial_json"]
        for e in events
        if e["type"] == "content_block_delta" and e["index"] == 0
    ]
    assert "".join(deltas) == BROKEN
    with pytest.raises(botocore.exceptions.ClientError) as refused:
        bedrock.invoke_model(modelId=MODEL_ID, body=body())
    assert "arguments" in refused.value.response["Error"]["Message"]


@pytest.mark.parametrize("client_name", ["gemini_client", "vertex_client"])
def test_gemini_and_vertex_ai(client_name: str, request: pytest.FixtureRequest) -> None:
    from google.genai import errors

    client = request.getfixturevalue(client_name)
    content = calls(
        {"name": "f", "id": "call_1", "arguments": SPACED},
        {"name": "g", "id": "call_1", "input": {}},
    )
    whole = client.models.generate_content(model="gemini-test", contents=content)
    streamed = list(client.models.generate_content_stream(model="gemini-test", contents=content))
    for found in (whole.function_calls, [c for s in streamed for c in s.function_calls or []]):
        assert [(c.id, c.args) for c in found] == [("call_1", json.loads(SPACED)), ("call_1", {})]
    for send in (
        client.models.generate_content,
        lambda **k: list(client.models.generate_content_stream(**k)),
    ):
        with pytest.raises(errors.ClientError) as refused:
            send(model="gemini-test", contents=calls())
        assert refused.value.code == 400
        assert "tool_calls.0.arguments: " in refused.value.message


NO_OBJECT = [
    "",
    "[1]",
    '"text"',
    "null",
    '{"a": 1} x',
    '{"a": 1, "a": 2}',
    '{"a": NaN}',
    '{"a": 1e400}',
    '{"a": 0.10000000000000000000001}',
    '{"a": "\\ud800"}',
]
"""Strings no wire that wants an object can send without changing them."""


@pytest.mark.parametrize("arguments", NO_OBJECT)
def test_what_is_not_an_object_as_written_is_refused(
    anthropic_client: Anthropic, arguments: str
) -> None:
    content = marker(blocks=[{"type": "tool_call", "name": "f", "arguments": arguments}])
    with pytest.raises(anthropic.BadRequestError) as refused:
        anthropic_client.messages.create(model="claude-test", max_tokens=100, messages=ask(content))
    assert "blocks.0.arguments: " in refused.value.body["error"]["message"]


def test_a_count_of_tokens_sends_no_call(anthropic_client: Anthropic) -> None:
    counted = anthropic_client.messages.count_tokens(model="claude-test", messages=ask(calls()))
    assert counted.input_tokens == 10


def test_an_error_is_answered_before_the_arguments_are_read(
    anthropic_client: Anthropic,
) -> None:
    content = marker(fault="429", tool_calls=BOTH)
    with pytest.raises(anthropic.RateLimitError):
        anthropic_client.messages.create(model="claude-test", max_tokens=100, messages=ask(content))


@pytest.mark.parametrize(
    "key", [{"input": {}, "arguments": "{}"}, {"arguments": {}}, {"id": 1}, {"arguments": 1}]
)
def test_a_call_that_cannot_be_read_is_refused(http: httpx.Client, key: dict[str, Any]) -> None:
    for content in (
        marker(tool_calls=[{"name": "f", **key}]),
        marker(blocks=[{"type": "tool_call", "name": "f", **key}]),
    ):
        answer = http.post(
            "/v1/chat/completions", json={"model": "gpt-test", "messages": ask(content)}
        )
        assert answer.status_code == 400


def test_the_log_keeps_what_was_scripted(openai_client: OpenAI, registry_server: Running) -> None:
    content = marker(
        text="",
        tool_calls=[{"name": "f", "id": "i", "arguments": BROKEN}, {"name": "g"}],
    )
    openai_client.chat.completions.create(model="gpt-test", messages=ask(content))
    (entry,) = registry_server.requests()
    assert entry["directive"]["tool_calls"] == [
        {"name": "f", "arguments": BROKEN, "id": "i"},
        {"name": "g", "input": {}},
    ]
    assert entry["directive"]["error_message"] == ""


def test_the_log_of_blocks(openai_client: OpenAI, registry_server: Running) -> None:
    blocks = [
        {"type": "tool_call", "name": "f", "arguments": BROKEN},
        {"type": "tool_call", "name": "g", "input": {"a": 1}},
    ]
    openai_client.chat.completions.create(model="gpt-test", messages=ask(marker(blocks=blocks)))
    (entry,) = registry_server.requests()
    assert entry["directive"]["blocks"] == blocks


# --- batches ---


def test_a_message_batch(anthropic_client: Anthropic) -> None:
    def params(content: str) -> dict[str, Any]:
        return {"model": "claude-test", "max_tokens": 100, "messages": ask(content)}

    batch = anthropic_client.messages.batches.create(
        requests=[
            {"custom_id": "a", "params": params(calls())},
            {"custom_id": "b", "params": params(marker(fault="429", error_message="slow down"))},
        ]
    )
    anthropic_client.messages.batches.retrieve(batch.id)
    lines = {x.custom_id: x for x in anthropic_client.messages.batches.results(batch.id)}
    assert "tool_calls.0.arguments: " in lines["a"].result.error.error.message
    assert lines["b"].result.error.error.message == "slow down"


def test_an_openai_batch(openai_client: OpenAI) -> None:
    lines = [
        {
            "custom_id": name,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "gpt-test", "messages": ask(content)},
        }
        for name, content in (("a", calls()), ("b", marker(fault="500", error_message="boom")))
    ]
    data = "\n".join(json.dumps(line) for line in lines).encode()
    file = openai_client.files.create(
        file=("batch.jsonl", io.BytesIO(data), "application/jsonl"), purpose="batch"
    )
    batch = openai_client.batches.create(
        input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h"
    )
    done = openai_client.batches.retrieve(batch.id)
    good = json.loads(openai_client.files.content(done.output_file_id).text)
    made = good["response"]["body"]["choices"][0]["message"]["tool_calls"]
    assert made[0]["function"]["arguments"] == BROKEN
    bad = json.loads(openai_client.files.content(done.error_file_id).text)
    assert bad["response"]["body"]["error"]["message"] == "boom"


# --- `error_message` ---

WORDS = "The server ate your request: é."


def says(fault: str, **more: Any) -> str:
    return marker(fault=fault, error_message=WORDS, **more)


@pytest.mark.parametrize(
    "fault", ["429", "500", "529", "400", "unauthorized", "context_too_long", "usage_limit"]
)
def test_openai_errors_carry_the_words(openai_client: OpenAI, fault: str) -> None:
    for create in (
        lambda **k: openai_client.chat.completions.create(messages=ask(says(fault)), **k),
        lambda **k: openai_client.responses.create(input=says(fault), **k),
    ):
        for stream in (False, True):
            with pytest.raises(openai.APIStatusError) as raised:
                create(model="gpt-test", stream=stream)
            assert raised.value.body["message"] == WORDS


def test_anthropic_errors_carry_the_words(anthropic_client: Anthropic) -> None:
    for fault in ("429", "overloaded", "usage_limit", "usage_not_included"):
        with pytest.raises(anthropic.APIStatusError) as raised:
            anthropic_client.messages.create(
                model="claude-test", max_tokens=1, messages=ask(says(fault))
            )
        assert raised.value.body["error"]["message"] == WORDS


def test_a_plan_without_the_model_says_the_words(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as raised:
        openai_client.responses.create(model="gpt-test", input=says("usage_not_included"))
    assert raised.value.body["message"] == WORDS


def test_midstream_without_a_stream_is_an_error_answer_that_carries_them(
    openai_client: OpenAI,
) -> None:
    with pytest.raises(openai.InternalServerError) as raised:
        openai_client.chat.completions.create(model="gpt-test", messages=ask(says("midstream")))
    assert raised.value.body["message"] == WORDS


def test_what_is_no_error_answer_ignores_them(openai_client: OpenAI) -> None:
    for content in (says("content_filter"), says("slow", delay_ms=0), marker(error_message="x")):
        answer = openai_client.chat.completions.create(model="gpt-test", messages=ask(content))
        assert WORDS not in answer.model_dump_json()
    chunks = openai_client.chat.completions.create(
        model="gpt-test", messages=ask(says("midstream", text="a long reply")), stream=True
    )
    with pytest.raises(openai.APIError) as raised:
        list(chunks)
    assert WORDS not in str(raised.value.body)


def test_other_protocols_carry_the_words(bedrock: Any, gemini_client: Any, server_url: str) -> None:
    from google.genai import errors

    with pytest.raises(botocore.exceptions.ClientError) as aws:
        bedrock.converse(
            modelId=MODEL_ID, messages=[{"role": "user", "content": [{"text": says("429")}]}]
        )
    assert aws.value.response["Error"]["Message"] == WORDS
    with pytest.raises(errors.ServerError) as google:
        gemini_client.models.generate_content(model="gemini-test", contents=says("500"))
    assert google.value.message == WORDS
    with OpenAI(base_url=f"{server_url}/deepseek", api_key=TEST_KEY, max_retries=0) as deepseek:
        with pytest.raises(openai.InternalServerError) as raised:
            deepseek.chat.completions.create(model="deepseek-chat", messages=ask(says("500")))
        assert raised.value.body["message"] == WORDS


@pytest.mark.parametrize("channel", ["query", "header"])
def test_the_url_and_the_header_say_it_too(http: httpx.Client, channel: str) -> None:
    text = 'fault=500;error_message="boom; 1, 2"'
    where: dict[str, Any] = (
        {"params": {"stuntllm": text}} if channel == "query" else {"headers": {"x-stuntllm": text}}
    )
    body = {"model": "gpt-test", "messages": ask("hello")}
    answer = http.post("/v1/chat/completions", json=body, **where)
    assert answer.json()["error"]["message"] == "boom; 1, 2"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/images/generations", {"model": "gpt-image-1", "prompt": "x"}),
        ("/v1/audio/speech", {"model": "tts-1", "input": "x", "voice": "alloy"}),
    ],
)
def test_a_filter_that_is_an_error_carries_the_words(
    http: httpx.Client, path: str, body: dict[str, Any]
) -> None:
    answer = http.post(
        path,
        json=body,
        headers={"x-stuntllm": f'fault=content_filter;error_message="{"no pictures"}"'},
    )
    assert answer.status_code == 400
    assert answer.json()["error"]["message"] == "no pictures"


def test_realtime_and_azure_errors_carry_the_words(openai_client: OpenAI, server_url: str) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(response={"instructions": says("500")})
        event = connection.recv()
    assert (event.type, event.error.message) == ("error", WORDS)
    with AzureOpenAI(
        azure_endpoint=server_url,
        api_key=TEST_KEY,
        api_version="2025-04-01-preview",
        max_retries=0,
    ) as azure:
        with pytest.raises(openai.RateLimitError) as raised:
            azure.chat.completions.create(model="gpt-test", messages=ask(says("429")))
        assert raised.value.body["message"] == WORDS


def test_the_defaults_table_sets_them() -> None:
    defaults = {
        "tool_calls": [{"name": "f", "id": "d", "arguments": BROKEN}],
        "error_message": WORDS,
    }
    with running(defaults=defaults) as mock:
        client = OpenAI(base_url=f"{mock.url}/v1", api_key=TEST_KEY, max_retries=0)
        answer = client.chat.completions.create(model="gpt-test", messages=ask("hello"))
        with pytest.raises(openai.InternalServerError) as raised:
            client.chat.completions.create(model="gpt-test", messages=ask(marker(fault="500")))
        client.close()
    (call,) = answer.choices[0].message.tool_calls
    assert (call.id, call.function.arguments) == ("d", BROKEN)
    assert raised.value.body["message"] == WORDS


UNREADABLE = [
    '{"a":1e-99999999999999999999}',
    '{"a":' + "[" * 990 + "]" * 990 + "}",
    '{"a":' * 100_000 + "1" + "}" * 100_000,
    '{"a":' * 101 + "1" + "}" * 101,
]
"""Strings whose parsing fails in ways of its own, or nests deeper than an answer can."""


@pytest.mark.parametrize("arguments", UNREADABLE, ids=["exponent", "deep", "deeper", "over"])
def test_what_cannot_be_parsed_is_the_same_400(http: httpx.Client, arguments: str) -> None:
    content = calls({"name": "f", "arguments": arguments})
    body = {"model": "claude-test", "max_tokens": 9, "messages": ask(content)}
    answer = http.post("/v1/messages", json=body)
    assert answer.status_code == 400
    assert "tool_calls.0.arguments: " in answer.json()["error"]["message"]


def test_nesting_up_to_the_limit_is_sent(anthropic_client: Anthropic) -> None:
    arguments = '{"a":' * 100 + "1" + "}" * 100
    content = calls({"name": "f", "arguments": arguments})
    answer = anthropic_client.messages.create(
        model="claude-test", max_tokens=9, messages=ask(content)
    )
    assert answer.content[0].input == json.loads(arguments)


def test_a_batch_errors_only_the_line_that_cannot_be_parsed(
    anthropic_client: Anthropic,
) -> None:
    contents = [calls({"name": "f", "arguments": a}) for a in UNREADABLE[:2]] + ["hello"]
    batch = anthropic_client.messages.batches.create(
        requests=[
            {
                "custom_id": str(number),
                "params": {"model": "claude-test", "max_tokens": 9, "messages": ask(content)},
            }
            for number, content in enumerate(contents)
        ]
    )
    anthropic_client.messages.batches.retrieve(batch.id)
    lines = {x.custom_id: x for x in anthropic_client.messages.batches.results(batch.id)}
    assert [lines[key].result.type for key in "012"] == ["errored", "errored", "succeeded"]


@pytest.mark.parametrize(
    ("directive", "key"),
    [
        ({"tool_calls": [{"name": "f", "arguments": "\ud800"}]}, "tool_calls.0.arguments"),
        ({"tool_calls": [{"name": "f", "id": "\udfff"}]}, "tool_calls.0.id"),
        ({"fault": "500", "error_message": "\ud800"}, "error_message"),
        ({"error_message": "\ud800"}, "error_message"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_a_lone_surrogate_is_refused_by_key(
    http: httpx.Client, directive: dict[str, Any], key: str, stream: bool
) -> None:
    body = {"model": "gpt-test", "messages": ask(marker(**directive)), "stream": stream}
    answer = http.post("/v1/chat/completions", json=body)
    assert answer.status_code == 400
    assert key in answer.json()["error"]["message"]
    assert http.get("/stuntllm/requests").status_code == 200


@pytest.mark.parametrize("directive", [{"fail_on": ["a\ud800"]}, {"tag": "a\ud800"}])
def test_the_log_answers_whatever_string_it_holds(
    directive: dict[str, Any], tmp_path: Path
) -> None:
    log_file = tmp_path / "log.jsonl"
    with running(log_file=str(log_file)) as mock:
        body = {"model": "gpt-test", "messages": ask(marker(**directive) + " é")}
        answer = httpx.post(f"{mock.url}/v1/chat/completions", json=body)
        assert answer.status_code == 200
        (entry,) = httpx.get(f"{mock.url}/stuntllm/requests").json()["requests"]
    ((name, value),) = directive.items()
    assert entry["directive"][name] == value
    assert json.loads(log_file.read_text())["directive"][name] == value


@pytest.mark.parametrize("fault", ["reset", "hang"])
def test_a_fault_with_no_answer_does_not_read_the_string(server_url: str, fault: str) -> None:
    content = marker(fault=fault, delay_ms=0, fail_times=1, tag=fault, tool_calls=BOTH)
    body = {"model": "claude-test", "max_tokens": 9, "messages": ask(content)}
    with pytest.raises(httpx.TransportError):
        httpx.post(f"{server_url}/v1/messages", json=body)
    # The count was spent by the fault, so the retry is answered, and now reads the string.
    assert httpx.post(f"{server_url}/v1/messages", json=body).status_code == 400


@pytest.mark.parametrize(
    ("own", "channel"),
    [("hello", "defaults"), (marker(output=3), "defaults"), (calls(), "body")],
)
def test_a_refusal_names_the_channel_the_call_came_on(own: str, channel: str) -> None:
    defaults = {"tool_calls": [{"name": "f", "arguments": "nope"}]}
    with running(defaults=defaults) as mock:
        body = {"model": "claude-test", "max_tokens": 9, "messages": ask(own)}
        answer = httpx.post(f"{mock.url}/v1/messages", json=body)
        batch = {"requests": [{"custom_id": "a", "params": body}]}
        made = httpx.post(f"{mock.url}/v1/messages/batches", json=batch).json()
        httpx.get(f"{mock.url}/v1/messages/batches/{made['id']}")
        results = httpx.get(f"{mock.url}/v1/messages/batches/{made['id']}/results")
    assert f"({channel} channel)" in answer.json()["error"]["message"]
    assert f"({channel} channel)" in results.json()["result"]["error"]["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_stored_response_is_retrieved_as_it_was_sent(openai_client: OpenAI, stream: bool) -> None:
    if stream:
        events = list(openai_client.responses.create(model="gpt-test", input=calls(), stream=True))
        created = events[-1].response
    else:
        created = openai_client.responses.create(model="gpt-test", input=calls())
    kept = openai_client.responses.retrieve(created.id)
    assert [(item.call_id, item.arguments) for item in kept.output] == [
        ("call_1", BROKEN),
        ("call_1", SPACED),
    ]
    assert kept.to_dict() == created.to_dict()
