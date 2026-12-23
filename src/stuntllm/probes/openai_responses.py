"""The probes of OpenAI Responses.

What an answer must do is read from OpenAI's API reference and from the `openai` SDK's models
of it. OpenResponses publishes a compliance suite for its own specification of this API
(https://www.openresponses.org/compliance), which is worth running beside these: it asks what
that specification says, and these ask what OpenAI's SDK and reference say. So a request only
OpenAI refuses, or a field only one of the two requires, is where they differ.
"""

from __future__ import annotations

import json
from typing import Any

from stuntllm.probes import Answer, Expectation, Level, Probe
from stuntllm.probes.openai_chat import OK, _refused

PROTOCOL = "openai_responses"
ROUTE = "/v1/responses"

TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "The weather in a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": True,
}
PLAIN = {"input": "Reply with the word ok."}
STREAMED = {**PLAIN, "stream": True}
WITH_TOOL = {
    "input": "What is the weather in Paris?",
    "tools": [TOOL],
    "tool_choice": {"type": "function", "name": "get_weather"},
}
CALLS = {"tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}], "text": ""}


def _data(answer: Answer, kind: str) -> list[dict[str, Any]]:
    return [data for name, data in answer.events if name == kind]


def _is_response(answer: Answer) -> bool:
    from openai.types.responses import Response

    Response.model_validate(answer.body)
    return True


def _are_events(answer: Answer) -> bool:
    from openai.types.responses import ResponseStreamEvent
    from pydantic import TypeAdapter

    adapter: TypeAdapter[Any] = TypeAdapter(ResponseStreamEvent)
    for name, data in answer.events:
        adapter.validate_python(data)
        if name != data["type"]:
            return False
    return bool(answer.events)


def _numbered(answer: Answer) -> bool:
    numbers = [data["sequence_number"] for _, data in answer.events]
    return numbers == sorted(set(numbers))


def _cut(response: dict[str, Any]) -> bool:
    """Whether the length limit ended the response, which may then hold no text."""
    return bool(
        response["status"] == "incomplete"
        and response["incomplete_details"]["reason"] == "max_output_tokens"
    )


def _ended(response: dict[str, Any]) -> bool:
    return bool(response["status"] == "completed" or _cut(response))


def _final(answer: Answer) -> dict[str, Any]:
    """The response the stream ends with."""
    name, data = answer.events[-1]
    if name not in ("response.completed", "response.incomplete"):
        raise ValueError("the stream does not end with its response")
    response: dict[str, Any] = data["response"]
    return response


def _framed(answer: Answer) -> bool:
    return answer.events[0][0] == "response.created" and _ended(_final(answer))


def _text_of(response: dict[str, Any]) -> str:
    return "".join(
        part["text"]
        for item in response["output"]
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    )


def _has_text(answer: Answer) -> bool:
    return bool(_text_of(answer.body)) or _cut(answer.body)


def _text_in_pieces(answer: Answer) -> bool:
    joined = "".join(data["delta"] for data in _data(answer, "response.output_text.delta"))
    final = _final(answer)
    return joined == _text_of(final) and (bool(joined) or _cut(final))


def _counts(usage: dict[str, Any]) -> bool:
    given, made = usage["input_tokens"], usage["output_tokens"]
    return bool(given > 0 and made >= 0 and usage["total_tokens"] == given + made)


def _is_call(item: dict[str, Any], arguments: str) -> bool:
    named = item["type"] == "function_call" and item["name"] == "get_weather"
    return bool(named and item["call_id"] and isinstance(json.loads(arguments), dict))


def _called(answer: Answer) -> bool:
    calls = [item for item in answer.body["output"] if item["type"] == "function_call"]
    return _is_call(calls[0], calls[0]["arguments"])


def _called_in_pieces(answer: Answer) -> bool:
    arguments = "".join(
        data["delta"] for data in _data(answer, "response.function_call_arguments.delta")
    )
    done = _data(answer, "response.output_item.done")
    calls = [data["item"] for data in done if data["item"]["type"] == "function_call"]
    return _is_call(calls[0], arguments)


RESPONSE = (
    OK,
    Expectation("the body is a response as the openai SDK models it", _is_response),
    Expectation(
        "it is completed, or cut off by the length limit", lambda answer: _ended(answer.body)
    ),
)
STREAM = (
    OK,
    Expectation(
        "the answer is server-sent events",
        lambda answer: answer.headers["content-type"].startswith("text/event-stream"),
    ),
    Expectation("every event is one the openai SDK models, named by its type", _are_events),
    Expectation("the events are numbered in order", _numbered),
    Expectation("the stream runs from response.created to the response's end", _framed),
)


def _refusal(name: str, request: dict[str, Any]) -> Probe:
    return Probe(
        name,
        PROTOCOL,
        Level.ERRORS,
        ROUTE,
        request,
        _refused(400, 422),
        refused_by_vendor=True,
    )


PROBES: tuple[Probe, ...] = (
    Probe("reachable", PROTOCOL, Level.REACHABLE, ROUTE, PLAIN, (OK,)),
    Probe(
        "response",
        PROTOCOL,
        Level.SHAPE,
        ROUTE,
        PLAIN,
        (
            *RESPONSE,
            Expectation("the output holds text, unless the length limit cut it off", _has_text),
        ),
    ),
    Probe(
        "stream",
        PROTOCOL,
        Level.STREAM,
        ROUTE,
        STREAMED,
        (*STREAM, Expectation("the text's pieces join to the answer's", _text_in_pieces)),
    ),
    Probe(
        "usage",
        PROTOCOL,
        Level.USAGE,
        ROUTE,
        PLAIN,
        (
            OK,
            Expectation(
                "usage counts the tokens, and its total is their sum",
                lambda answer: _counts(answer.body["usage"]),
            ),
        ),
    ),
    Probe(
        "stream_usage",
        PROTOCOL,
        Level.USAGE,
        ROUTE,
        STREAMED,
        (
            *STREAM,
            Expectation(
                "the final response has the usage",
                lambda answer: _counts(_final(answer)["usage"]),
            ),
        ),
    ),
    Probe(
        "function_call",
        PROTOCOL,
        Level.TOOL_CALLS,
        ROUTE,
        WITH_TOOL,
        (*RESPONSE, Expectation("the forced function is called, its arguments JSON", _called)),
        directive=CALLS,
        optional=True,
    ),
    Probe(
        "stream_function_call",
        PROTOCOL,
        Level.TOOL_CALLS,
        ROUTE,
        {**WITH_TOOL, "stream": True},
        (
            *STREAM,
            Expectation(
                "the pieces of the arguments join to the forced function's", _called_in_pieces
            ),
        ),
        directive=CALLS,
        optional=True,
    ),
    _refusal("unknown_parameter", {**PLAIN, "stuntllm_unknown_parameter": True}),
    _refusal("wrong_type", {"input": 7}),
    _refusal("out_of_range", {**PLAIN, "temperature": 3}),
    Probe(
        "wrong_key",
        PROTOCOL,
        Level.ERRORS,
        ROUTE,
        PLAIN,
        _refused(401, 403),
        directive={"fault": "unauthorized"},
        wrong_key=True,
    ),
)
