"""A request with no directive that forces a shape on its answer, a tool call or a structured
output, is answered in that shape once providers are declared. Each provider's official SDK
asks and parses what came back."""

from __future__ import annotations

import json
from collections.abc import Iterator
from enum import StrEnum
from typing import Annotated, Any, Literal

import anthropic
import openai
import pytest
from google import genai
from google.genai import types
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

from stuntllm.config import ConfigError
from stuntllm.conftest import boto
from stuntllm.testing import Running, running
from stuntllm.vendors.tests.test_usage import (
    BEDROCK_MODEL,
    PROVIDERS,
    USAGE,
    ask,
    claude_at,
    gpt_at,
)


class Unit(StrEnum):
    CELSIUS = "celsius"
    FAHRENHEIT = "fahrenheit"


class Place(BaseModel):
    city: str
    days: int = Field(ge=1, le=14)


class Node(BaseModel):
    value: int
    next: Node | None
    children: list[Node]


class Forecast(BaseModel):
    place: Place
    readings: list[float] = Field(min_length=2)
    unit: Unit
    note: str | None
    tree: Node


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"city": {"type": "string", "minLength": 2}, "unit": {"enum": ["c", "f"]}},
    "required": ["city", "unit"],
    "additionalProperties": False,
}
CITY = {"city": "aa", "unit": "c"}
OTHER = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def chat_tool(name: str, schema: dict[str, Any]) -> Any:
    return {"type": "function", "function": {"name": name, "parameters": schema}}


CHAT_TOOLS = [chat_tool("first", OTHER), chat_tool("weather", SCHEMA)]
CHAT_FORMAT: Any = {"type": "json_schema", "json_schema": {"name": "w", "schema": SCHEMA}}
RESPONSES_TOOLS: Any = [
    {"type": "function", "name": "first", "parameters": OTHER, "strict": False},
    {"type": "function", "name": "weather", "parameters": SCHEMA, "strict": False},
]
CLAUDE_TOOLS: Any = [
    {"name": "first", "input_schema": OTHER},
    {"name": "weather", "input_schema": SCHEMA},
]
CONVERSE_TOOLS = [
    {"toolSpec": {"name": "first", "inputSchema": {"json": OTHER}}},
    {"toolSpec": {"name": "weather", "inputSchema": {"json": SCHEMA}}},
]


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    with running(providers=PROVIDERS, usage=USAGE, log_capacity=1000) as mock:
        yield mock


@pytest.fixture
def url(standing: Running) -> Iterator[str]:
    standing.reset()
    yield standing.url
    standing.reset()


# --- OpenAI ---


@pytest.mark.parametrize("model", ["gpt-plain", "gpt-reason"])
def test_openai_parse_returns_the_model(url: str, model: str) -> None:
    with gpt_at(url) as gpt:
        chat = gpt.chat.completions.parse(model=model, messages=ask(), response_format=Forecast)
        with gpt.chat.completions.stream(
            model=model, messages=ask(), response_format=Forecast
        ) as stream:
            streamed = stream.get_final_completion()
        response = gpt.responses.parse(model=model, input="hi", text_format=Forecast)
        with gpt.responses.stream(model=model, input="hi", text_format=Forecast) as events:
            final = events.get_final_response()
    for parsed in (
        chat.choices[0].message.parsed,
        streamed.choices[0].message.parsed,
        response.output_parsed,
        final.output_parsed,
    ):
        assert isinstance(parsed, Forecast)
        assert (parsed.place.days, parsed.unit, parsed.tree.children) == (1, Unit.CELSIUS, [])
        assert len(parsed.readings) == 2
    assert chat.choices[0].finish_reason == "stop"
    assert chat.usage is not None
    assert chat.usage.completion_tokens == 200


def test_json_object_mode_answers_an_empty_object(url: str) -> None:
    with gpt_at(url) as gpt:
        chat = gpt.chat.completions.create(
            model="gpt-plain", messages=ask(), response_format={"type": "json_object"}
        )
        response = gpt.responses.create(
            model="gpt-plain", input="hi", text={"format": {"type": "json_object"}}
        )
    assert chat.choices[0].message.content == response.output_text == "{}"


@pytest.mark.parametrize(
    ("choice", "called", "arguments"),
    [
        ("required", "first", {"n": 0}),
        ({"type": "function", "function": {"name": "weather"}}, "weather", CITY),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "function", "function": {"name": "weather"}}],
                },
            },
            "weather",
            CITY,
        ),
    ],
    ids=["required", "named", "allowed_tools"],
)
def test_chat_answers_the_forced_call(
    url: str, choice: Any, called: str, arguments: dict[str, Any]
) -> None:
    asked: dict[str, Any] = {
        "model": "gpt-plain",
        "messages": ask(),
        "tools": CHAT_TOOLS,
        "tool_choice": choice,
        # A forced tool wins over a format.
        "response_format": CHAT_FORMAT,
    }
    with gpt_at(url) as gpt:
        whole = gpt.chat.completions.create(**asked)
        with gpt.chat.completions.stream(**asked) as stream:
            streamed = stream.get_final_completion()
    for answer in (whole, streamed):
        (call,) = answer.choices[0].message.tool_calls or []
        assert call.function.name == called  # type: ignore[union-attr]
        assert json.loads(call.function.arguments) == arguments  # type: ignore[union-attr]
        named = isinstance(choice, dict) and choice["type"] == "function"
        assert answer.choices[0].finish_reason == ("stop" if named else "tool_calls")
        assert not answer.choices[0].message.content


@pytest.mark.parametrize(
    "choice",
    [
        "required",
        {"type": "function", "name": "weather"},
        {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "weather"}],
        },
    ],
    ids=["required", "named", "allowed_tools"],
)
def test_responses_answers_the_forced_call_and_keeps_it(url: str, choice: Any) -> None:
    asked: dict[str, Any] = {
        "model": "gpt-plain",
        "input": "hi",
        "tools": RESPONSES_TOOLS,
        "tool_choice": choice,
    }
    with gpt_at(url) as gpt:
        whole = gpt.responses.create(**asked)
        events = list(gpt.responses.create(**asked, stream=True))
        kept = gpt.responses.retrieve(whole.id)
        call = next(item for item in whole.output if item.type == "function_call")
        # The choice stays forced with the tool's result in hand, so it calls again.
        again = gpt.responses.create(
            **{
                **asked,
                "input": [{"type": "function_call_output", "call_id": call.call_id, "output": "1"}],
                "previous_response_id": whole.id,
            }
        )
    expected = ("first", {"n": 0}) if choice == "required" else ("weather", CITY)
    for response in (whole, events[-1].response, kept, again):  # type: ignore[union-attr]
        (found,) = [item for item in response.output if item.type == "function_call"]
        assert (found.name, json.loads(found.arguments)) == expected
        assert response.status == "completed"


def test_a_tool_result_under_a_forced_choice_calls_again(url: str) -> None:
    messages: Any = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]
    with gpt_at(url) as gpt:
        answer = gpt.chat.completions.create(
            model="gpt-plain", messages=messages, tools=CHAT_TOOLS, tool_choice="required"
        )
    assert answer.choices[0].finish_reason == "tool_calls"


# --- Anthropic ---


@pytest.mark.parametrize(
    ("choice", "called", "given"),
    [
        ({"type": "any"}, "first", {"n": 0}),
        ({"type": "tool", "name": "weather"}, "weather", CITY),
    ],
    ids=["any", "tool"],
)
def test_anthropic_answers_the_forced_call(
    url: str, choice: Any, called: str, given: dict[str, Any]
) -> None:
    asked: dict[str, Any] = {
        "model": "claude-plain",
        "max_tokens": 1024,
        "messages": ask(),
        "tools": CLAUDE_TOOLS,
        "tool_choice": choice,
    }
    with claude_at(url) as claude:
        whole = claude.messages.create(**asked)
        with claude.messages.stream(**asked) as stream:
            streamed = stream.get_final_message()
    for message in (whole, streamed):
        (block,) = message.content
        assert block.type == "tool_use"
        assert (block.name, block.input, message.stop_reason) == (called, given, "tool_use")
        assert message.usage.output_tokens == 300


class Report(BaseModel):
    """No numeric or length bound: the `anthropic` SDK moves those out of the schema and into
    a description, where nothing but a model reads them."""

    unit: Unit
    note: str | None
    tree: Node


def test_anthropic_structured_output_parses(url: str) -> None:
    asked: dict[str, Any] = {"model": "claude-plain", "max_tokens": 1024, "messages": ask()}
    with claude_at(url) as claude:
        parsed = claude.messages.parse(**asked, output_format=Report)
        with claude.messages.stream(**asked, output_format=Report) as stream:
            streamed = stream.get_final_message()
        older = claude.messages.create(
            **asked, extra_body={"output_format": {"type": "json_schema", "schema": SCHEMA}}
        )
    assert isinstance(parsed.parsed_output, Report)
    assert isinstance(streamed.parsed_output, Report)
    assert json.loads(older.content[0].text) == CITY  # type: ignore[union-attr]
    assert older.stop_reason == "end_turn"


# --- Bedrock Converse and InvokeModel ---


def converse(url: str, **asked: Any) -> tuple[dict[str, Any], str, str]:
    """A Converse answer, and what its stream says: the joined deltas and the stop reason."""
    client = boto("bedrock-runtime", f"{url}/bedrock")
    request: dict[str, Any] = {
        "modelId": BEDROCK_MODEL,
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        **asked,
    }
    try:
        whole = client.converse(**request)
        joined, stop = "", ""
        for event in client.converse_stream(**request)["stream"]:
            delta = event.get("contentBlockDelta", {}).get("delta", {})
            joined += delta.get("text", "") or delta.get("toolUse", {}).get("input", "")
            stop = event.get("messageStop", {}).get("stopReason", stop)
    finally:
        client.close()
    return whole, joined, stop


@pytest.mark.parametrize(
    ("choice", "called", "given"),
    [({"any": {}}, "first", {"n": 0}), ({"tool": {"name": "weather"}}, "weather", CITY)],
    ids=["any", "tool"],
)
def test_converse_answers_the_forced_call(
    url: str, choice: Any, called: str, given: dict[str, Any]
) -> None:
    whole, joined, stop = converse(url, toolConfig={"tools": CONVERSE_TOOLS, "toolChoice": choice})
    (block,) = whole["output"]["message"]["content"]
    assert (block["toolUse"]["name"], block["toolUse"]["input"]) == (called, given)
    assert json.loads(joined) == given
    assert whole["stopReason"] == stop == "tool_use"


def test_converse_structured_output(url: str) -> None:
    form = {"type": "json_schema", "structure": {"jsonSchema": {"schema": json.dumps(SCHEMA)}}}
    whole, joined, stop = converse(url, outputConfig={"textFormat": form})
    (block,) = whole["output"]["message"]["content"]
    assert json.loads(block["text"]) == json.loads(joined) == CITY
    assert whole["stopReason"] == stop == "end_turn"


def test_invoke_model_takes_the_messages_shape(url: str) -> None:
    client = boto("bedrock-runtime", f"{url}/bedrock")
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": ask(),
        "tools": CLAUDE_TOOLS,
        "tool_choice": {"type": "tool", "name": "weather"},
    }
    try:
        answer = client.invoke_model(modelId=BEDROCK_MODEL, body=json.dumps(body))
        message = json.loads(answer["body"].read())
    finally:
        client.close()
    assert message["content"][0]["input"] == CITY


# --- Gemini ---


def gemini(url: str, **config: Any) -> tuple[Any, list[Any]]:
    client = genai.Client(api_key="x", http_options=types.HttpOptions(base_url=f"{url}/google"))
    try:
        asked: dict[str, Any] = {
            "model": "gemini-flash",
            "contents": "hi",
            "config": types.GenerateContentConfig(**config),
        }
        return (
            client.models.generate_content(**asked),
            list(client.models.generate_content_stream(**asked)),
        )
    finally:
        client.close()


DECLARED = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(name="first", parameters_json_schema=OTHER),
        types.FunctionDeclaration(
            name="weather",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "city": types.Schema(type=types.Type.STRING, min_length=2),
                    "unit": types.Schema(type=types.Type.STRING, enum=["c", "f"]),
                    "days": types.Schema(type=types.Type.INTEGER, nullable=True, minimum=1),
                },
                required=["city", "unit", "days"],
            ),
        ),
    ]
)


@pytest.mark.parametrize(
    ("allowed", "called", "given"),
    [(None, "first", {"n": 0}), (["weather"], "weather", {**CITY, "days": 1})],
    ids=["any", "allowed"],
)
def test_gemini_answers_the_forced_call(
    url: str, allowed: list[str] | None, called: str, given: dict[str, Any]
) -> None:
    calling = types.FunctionCallingConfig(mode="ANY", allowed_function_names=allowed)
    whole, chunks = gemini(
        url, tools=[DECLARED], tool_config=types.ToolConfig(function_calling_config=calling)
    )
    for calls in (whole.function_calls, [c for one in chunks for c in one.function_calls or []]):
        (call,) = calls
        assert (call.name, call.args) == (called, given)
    assert whole.candidates[0].finish_reason == "STOP"


@pytest.mark.parametrize("key", ["response_schema", "response_json_schema"])
def test_gemini_structured_output(url: str, key: str) -> None:
    given: Any = Place if key == "response_schema" else Forecast.model_json_schema()
    whole, chunks = gemini(url, response_mime_type="application/json", **{key: given})
    text = "".join(chunk.text or "" for chunk in chunks)
    assert text == whole.text
    if key == "response_schema":
        assert whole.parsed == Place(city="", days=1)
    else:
        Forecast.model_validate_json(text)
        Draft202012Validator(given).validate(json.loads(text))


def test_gemini_json_mime_with_no_schema(url: str) -> None:
    whole, _ = gemini(url, response_mime_type="application/json")
    assert whole.text == "{}"


# --- the request's limit ---


def test_a_limit_cuts_a_structured_answer_only_when_it_does_not_fit(url: str) -> None:
    with gpt_at(url) as gpt:
        fits = gpt.chat.completions.create(
            model="gpt-plain", messages=ask(), response_format=CHAT_FORMAT, max_tokens=20
        )
        cut = gpt.chat.completions.create(
            model="gpt-plain", messages=ask(), response_format=CHAT_FORMAT, max_tokens=2
        )
        with pytest.raises(openai.LengthFinishReasonError):
            gpt.chat.completions.parse(
                model="gpt-plain", messages=ask(), response_format=Forecast, max_tokens=2
            )
    assert fits.choices[0].finish_reason == "stop"
    assert json.loads(fits.choices[0].message.content or "") == CITY
    assert cut.choices[0].finish_reason == "length"
    assert cut.choices[0].message.content == json.dumps(CITY, separators=(",", ":"))[:8]
    assert cut.usage is not None
    assert cut.usage.completion_tokens == 2


def test_a_tool_call_over_the_limit_is_left_out(url: str) -> None:
    asked: dict[str, Any] = {
        "model": "claude-plain",
        "messages": ask(),
        "tools": CLAUDE_TOOLS,
        "tool_choice": {"type": "tool", "name": "weather"},
    }
    with claude_at(url) as claude:
        fits = claude.messages.create(**asked, max_tokens=8)
        cut = claude.messages.create(**asked, max_tokens=2)
        with claude.messages.stream(**asked, max_tokens=2) as stream:
            streamed = stream.get_final_message()
    assert fits.stop_reason == "tool_use"
    for message in (cut, streamed):
        assert (message.stop_reason, message.content) == ("max_tokens", [])
        assert message.usage.output_tokens == 2


# --- batches ---


def test_the_lines_of_a_batch_are_shaped(url: str) -> None:
    params: Any = {
        "model": "claude-plain",
        "max_tokens": 64,
        "messages": ask(),
        "tools": CLAUDE_TOOLS,
        "tool_choice": {"type": "tool", "name": "weather"},
    }
    line = {
        "custom_id": "a",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "gpt-plain", "messages": ask(), "response_format": CHAT_FORMAT},
    }
    providers = {
        "anthropic": {
            "prefix": "anthropic",
            "protocols": ["anthropic_messages", "anthropic_batches"],
            # A batch's create names no model, which only such a provider takes.
            "unknown_models": "answer",
            "models": {"claude-plain": {}},
        },
        "openai": {
            "prefix": "oa",
            "protocols": ["openai_chat", "openai_batch", "openai_files"],
            "unknown_models": "answer",
            "models": {"gpt-plain": {}},
        },
    }
    named = {
        **line,
        "custom_id": "b",
        "body": {
            "model": "gpt-plain",
            "messages": ask(),
            "tools": CHAT_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "weather"}},
        },
    }
    with (
        running(providers=providers) as mock,
        claude_at(mock.url) as claude,
        gpt_at(mock.url) as gpt,
    ):
        batch = claude.messages.batches.create(requests=[{"custom_id": "a", "params": params}])
        claude.messages.batches.retrieve(batch.id)
        (result,) = claude.messages.batches.results(batch.id)
        lines = f"{json.dumps(line)}\n{json.dumps(named)}".encode()
        file = gpt.files.create(file=("in.jsonl", lines), purpose="batch")
        job = gpt.batches.create(
            input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h"
        )
        job = gpt.batches.retrieve(job.id)
        assert job.output_file_id is not None
        output = gpt.files.content(job.output_file_id).text.splitlines()
        answered, called = (json.loads(one) for one in output)
    assert called["response"]["body"]["choices"][0]["finish_reason"] == "stop"
    assert result.result.type == "succeeded"
    assert result.result.message.content[0].input == CITY  # type: ignore[union-attr]
    content = answered["response"]["body"]["choices"][0]["message"]["content"]
    assert json.loads(content) == CITY


# --- what stays as it was ---


def unshaped(url: str, **asked: Any) -> Any:
    """A Chat Completions answer to a request that would otherwise force a shape."""
    with gpt_at(url) as gpt:
        return gpt.chat.completions.create(
            **{"model": "gpt-plain", "messages": ask(), "tools": CHAT_TOOLS, **asked}
        ).choices[0]


def is_prose(choice: Any) -> bool:
    return not choice.message.tool_calls and choice.message.content.endswith(".")


@pytest.mark.parametrize(
    "asked",
    [
        {},
        {"tool_choice": "auto"},
        {"tool_choice": "none"},
        {"tool_choice": {"type": "function", "function": {"name": "absent"}}},
        {"response_format": {"type": "text"}},
        # No instance can be vouched for.
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "p", "schema": {"type": "string", "pattern": "^x+$"}},
            }
        },
        {"tools": [chat_tool("deep", {"$ref": "#"})], "tool_choice": "required"},
    ],
    ids=["no choice", "auto", "none", "absent tool", "text", "pattern", "endless"],
)
def test_what_forces_nothing_is_answered_as_before(url: str, asked: dict[str, Any]) -> None:
    choice = unshaped(url, **asked)
    assert (is_prose(choice), choice.finish_reason) == (True, "stop")


def test_a_request_with_a_directive_is_not_shaped(url: str) -> None:
    choice = unshaped(url, tool_choice="required", messages=ask('hi [[stuntllm:{"output": 7}]]'))
    assert (choice.message.content, choice.message.tool_calls) == ("ok", None)


def test_a_refused_request_stays_refused(url: str) -> None:
    with claude_at(url) as claude, pytest.raises(anthropic.BadRequestError):
        claude.messages.create(
            model="claude-legacy",
            max_tokens=100,
            messages=ask(),
            tools=CLAUDE_TOOLS,
            tool_choice={"type": "any"},
            thinking={"type": "enabled", "budget_tokens": 1024},
        )


@pytest.mark.parametrize(
    "defaults",
    [{"text": "pong"}, {"output": 1000}, {"blocks": [{"type": "text", "text": "pong"}]}],
    ids=["text", "output", "blocks"],
)
def test_a_defaults_table_that_scripts_the_answer_is_not_shaped(
    defaults: dict[str, Any],
) -> None:
    with running(providers=PROVIDERS, defaults=defaults) as mock:
        assert unshaped(mock.url, tool_choice="required").message.tool_calls is None


def test_a_defaults_table_that_scripts_no_content_keeps_the_shape() -> None:
    with running(providers=PROVIDERS, defaults={"tag": "run"}) as mock:
        assert unshaped(mock.url, tool_choice="required").finish_reason == "tool_calls"


@pytest.mark.parametrize("where", ["file", "provider", "model"])
def test_shaped_false_turns_it_off(where: str) -> None:
    off = {"shaped": False}
    model: dict[str, Any] = {"usage": off} if where == "model" else {}
    provider: dict[str, Any] = {
        "prefix": "oa",
        "protocols": ["openai_chat"],
        "models": {"gpt-plain": model},
    }
    if where == "provider":
        provider["usage"] = off
    usage = off if where == "file" else {}
    with running(providers={"openai": provider}, usage=usage) as mock:
        assert is_prose(unshaped(mock.url, tool_choice="required"))


def test_shaped_takes_true_or_false() -> None:
    with pytest.raises(ConfigError, match="shaped: expected true or false"):
        running(providers=PROVIDERS, usage={"shaped": "no"})


def test_a_bare_mock_is_as_it_was(server_url: str) -> None:
    with openai.OpenAI(base_url=f"{server_url}/v1", api_key="x", max_retries=0) as gpt:
        choice = gpt.chat.completions.create(
            model="gpt-5", messages=ask(), tools=CHAT_TOOLS, tool_choice="required"
        ).choices[0]
    assert (choice.message.content, choice.message.tool_calls) == ("ok", None)


def test_a_named_chat_function_ends_with_stop(url: str) -> None:
    # OpenAI's earlier function calling guide: a forced function ends with `stop`.
    asked: dict[str, Any] = {
        "model": "gpt-plain",
        "messages": ask(),
        "tools": CHAT_TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "weather"}},
    }
    with gpt_at(url) as gpt:
        whole = gpt.chat.completions.create(**asked)
        with gpt.chat.completions.stream(**asked) as stream:
            streamed = stream.get_final_completion()
        parsed = gpt.chat.completions.parse(
            **{
                **asked,
                "tools": [openai.pydantic_function_tool(Place, name="weather")],
            }
        )
        scripted = gpt.chat.completions.create(
            **{**asked, "messages": ask('hi [[stuntllm:{"tool_calls": [{"name": "f"}]}]]')}
        )
    for answer in (whole, streamed, parsed):
        assert answer.choices[0].finish_reason == "stop"
        assert len(answer.choices[0].message.tool_calls or []) == 1
    call = (parsed.choices[0].message.tool_calls or [])[0]
    assert call.function.parsed_arguments == Place(city="", days=1)  # type: ignore[union-attr]
    assert scripted.choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    "asked",
    [
        {
            "tool_choice": {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "weather"}}],
                },
            }
        },
        # A forced custom tool is not answered by the format either.
        {
            "tool_choice": {"type": "custom", "custom": {"name": "c"}},
            "response_format": CHAT_FORMAT,
        },
    ],
    ids=["allowed_tools auto", "custom beside a format"],
)
def test_neither_a_call_nor_a_format_is_forced(url: str, asked: dict[str, Any]) -> None:
    assert is_prose(unshaped(url, **asked))


def test_the_room_under_a_limit_is_what_reasoning_leaves(url: str) -> None:
    # The JSON is 24 bytes: six tokens. Half of a limit of eight is reasoning.
    asked: dict[str, Any] = {
        "messages": ask(),
        "response_format": CHAT_FORMAT,
        "max_completion_tokens": 8,
    }
    with gpt_at(url) as gpt:
        plain = gpt.chat.completions.create(model="gpt-plain", **asked)
        reasoning = gpt.chat.completions.create(model="gpt-reason", **asked)
    assert plain.choices[0].finish_reason == "stop"
    assert reasoning.choices[0].finish_reason == "length"


@pytest.mark.parametrize(
    "options",
    [{"usage": {"shaped": False}}, {"defaults": {"text": "pong"}}],
    ids=["shaped false", "scripting defaults"],
)
def test_the_lines_of_a_batch_are_left_alone_too(options: dict[str, Any]) -> None:
    line = {
        "custom_id": "a",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "gpt-plain", "messages": ask(), "response_format": CHAT_FORMAT},
    }
    providers = {
        "openai": {
            "prefix": "oa",
            "protocols": ["openai_chat", "openai_batch", "openai_files"],
            "unknown_models": "answer",
            "models": {"gpt-plain": {}},
        }
    }
    with running(providers=providers, **options) as mock, gpt_at(mock.url) as gpt:
        file = gpt.files.create(file=("in.jsonl", json.dumps(line).encode()), purpose="batch")
        job = gpt.batches.create(
            input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h"
        )
        job = gpt.batches.retrieve(job.id)
        assert job.output_file_id is not None
        answered = json.loads(gpt.files.content(job.output_file_id).text)
    content = answered["response"]["body"]["choices"][0]["message"]["content"]
    assert content == ("pong" if "defaults" in options else "ok")


def test_a_compatible_provider_ends_a_named_call_with_tool_calls() -> None:
    provider = {"prefix": "ds", "protocols": ["openai_compatible"], "models": {"deepseek-chat": {}}}
    with (
        running(providers={"deepseek": provider}) as mock,
        openai.OpenAI(base_url=f"{mock.url}/ds/deepseek", api_key="x", max_retries=0) as client,
    ):
        asked: dict[str, Any] = {
            "model": "deepseek-chat",
            "messages": ask(),
            "tools": CHAT_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "weather"}},
        }
        whole = client.chat.completions.create(**asked)
        with client.chat.completions.stream(**asked) as stream:
            streamed = stream.get_final_completion()
    for answer in (whole, streamed):
        assert answer.choices[0].finish_reason == "tool_calls"
        assert len(answer.choices[0].message.tool_calls or []) == 1


# --- discriminated unions ---


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"


class Discriminated(BaseModel):
    pet: Annotated[Cat | Dog, Field(discriminator="kind")]
    spare: Annotated[Cat | Dog, Field(discriminator="kind")] | None
    pets: list[Annotated[Dog | Cat, Field(discriminator="kind")]] = Field(min_length=1)


class Plain(BaseModel):
    pet: Cat | Dog


@pytest.mark.parametrize("model", [Discriminated, Plain])
def test_openai_takes_a_union_whose_tag_has_a_default(url: str, model: type[BaseModel]) -> None:
    # The model's own schema leaves a tag with a default out of `required`.
    asked: Any = {
        "type": "json_schema",
        "json_schema": {"name": "p", "schema": model.model_json_schema()},
    }
    with gpt_at(url) as gpt:
        chat = gpt.chat.completions.create(model="gpt-plain", messages=ask(), response_format=asked)
        parsed = gpt.chat.completions.parse(
            model="gpt-plain", messages=ask(), response_format=model
        )
    content = json.loads(chat.choices[0].message.content or "")
    Draft202012Validator(model.model_json_schema()).validate(content)
    assert content["pet"]["kind"] in ("cat", "dog")
    assert model.model_validate(content)
    assert isinstance(parsed.choices[0].message.parsed, model)


@pytest.mark.parametrize("model", [Discriminated, Plain])
def test_anthropic_takes_a_union_whose_tag_has_a_default(url: str, model: type[BaseModel]) -> None:
    with claude_at(url) as claude:
        whole = claude.messages.parse(
            model="claude-plain", max_tokens=200, messages=ask(), output_format=model
        )
        with claude.messages.stream(
            model="claude-plain", max_tokens=200, messages=ask(), output_format=model
        ) as stream:
            streamed = stream.get_final_message()
    assert isinstance(whole.parsed_output, model)
    assert isinstance(streamed.parsed_output, model)
