"""The probes of Anthropic Messages.

What an answer must do is read from Anthropic's API reference and from the `anthropic` SDK's
models of it. The SDK is imported when an expectation is checked, so that reading the probes
needs nothing beyond the package.
"""

from __future__ import annotations

import json
from typing import Any

from stuntllm.probes import Answer, Expectation, Level, Probe

PROTOCOL = "anthropic_messages"
ROUTE = "/v1/messages"

PROMPT = [{"role": "user", "content": "Reply with the word ok."}]
TOOL = {
    "name": "get_weather",
    "description": "The weather in a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
PLAIN = {"max_tokens": 1024, "messages": PROMPT}
"""Room for a model that thinks before a short answer; one that still spends it all is cut off."""
STREAMED = {**PLAIN, "stream": True}
WITH_TOOL = {
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [TOOL],
    "tool_choice": {"type": "tool", "name": "get_weather"},
}
CALLS = {"tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}], "text": ""}


def _events(answer: Answer) -> list[tuple[str | None, Any]]:
    """The stream without its pings, which may come anywhere."""
    return [(name, data) for name, data in answer.events if name != "ping"]


def _data(answer: Answer, kind: str) -> list[dict[str, Any]]:
    return [data for name, data in _events(answer) if name == kind]


def _is_message(answer: Answer) -> bool:
    from anthropic.types import Message

    Message.model_validate(answer.body)
    return True


def _are_events(answer: Answer) -> bool:
    from anthropic.types import RawMessageStreamEvent
    from pydantic import TypeAdapter

    adapter: TypeAdapter[Any] = TypeAdapter(RawMessageStreamEvent)
    for name, data in _events(answer):
        adapter.validate_python(data)
        if data["type"] != name:
            return False
    return bool(_events(answer))


def _in_order(answer: Answer) -> bool:
    """`message_start`, each block opened, filled and closed in turn, `message_delta`,
    `message_stop`."""
    names = [(name, data.get("index")) for name, data in _events(answer)]
    if [names[0][0], names[-2][0], names[-1][0]] != [
        "message_start",
        "message_delta",
        "message_stop",
    ]:
        return False
    open_block: int | None = None
    blocks = 0
    for name, index in names[1:-2]:
        if name == "content_block_start" and open_block is None and index == blocks:
            open_block, blocks = index, blocks + 1
        elif name == "content_block_delta" and open_block is not None and index == open_block:
            continue
        elif name == "content_block_stop" and open_block is not None and index == open_block:
            open_block = None
        else:
            return False
    return open_block is None and (blocks > 0 or _cut_in_stream(answer))


def _cut_in_stream(answer: Answer) -> bool:
    """Whether the length limit ended the answer, which may then hold no text."""
    ends = _data(answer, "message_delta")
    return bool(ends) and ends[-1]["delta"]["stop_reason"] == "max_tokens"


def _has_text(answer: Answer) -> bool:
    if answer.body["stop_reason"] == "max_tokens":
        return True
    return any(block["type"] == "text" and block["text"] for block in answer.body["content"])


def _text_in_pieces(answer: Answer) -> bool:
    return _cut_in_stream(answer) or any(
        data["delta"]["type"] == "text_delta" and data["delta"]["text"]
        for data in _data(answer, "content_block_delta")
    )


def _used(answer: Answer) -> bool:
    usage = answer.body["usage"]
    return bool(usage["input_tokens"] > 0 and usage["output_tokens"] > 0)


def _used_in_stream(answer: Answer) -> bool:
    start = _data(answer, "message_start")[0]["message"]["usage"]
    end = _data(answer, "message_delta")[-1]["usage"]
    return bool(start["input_tokens"] > 0 and end["output_tokens"] > 0)


def _called(answer: Answer) -> bool:
    call = next(block for block in answer.body["content"] if block["type"] == "tool_use")
    return bool(call["id"] and call["name"] == "get_weather" and isinstance(call["input"], dict))


def _called_in_pieces(answer: Answer) -> bool:
    start = next(
        data
        for data in _data(answer, "content_block_start")
        if data["content_block"]["type"] == "tool_use"
    )
    pieces = "".join(
        data["delta"]["partial_json"]
        for data in _data(answer, "content_block_delta")
        if data["index"] == start["index"] and data["delta"]["type"] == "input_json_delta"
    )
    named = start["content_block"]["name"] == "get_weather" and start["content_block"]["id"]
    return bool(named and isinstance(json.loads(pieces), dict))


def _is_error(answer: Answer) -> bool:
    body = answer.body
    return (
        body["type"] == "error"
        and isinstance(body["error"]["type"], str)
        and isinstance(body["error"]["message"], str)
    )


OK = Expectation("answers 200", lambda answer: answer.status == 200)
MESSAGE = (
    OK,
    Expectation("the body is a message as the anthropic SDK models it", _is_message),
)
STREAM = (
    OK,
    Expectation(
        "the answer is server-sent events",
        lambda answer: answer.headers["content-type"].startswith("text/event-stream"),
    ),
    Expectation("every event is one the anthropic SDK models, under its type's name", _are_events),
    Expectation("the events come in the Messages order", _in_order),
)


def _refused(*statuses: int) -> tuple[Expectation, ...]:
    return (
        Expectation(
            f"answers {' or '.join(map(str, statuses))}", lambda answer: answer.status in statuses
        ),
        Expectation("the body is Anthropic's error with a type and a message", _is_error),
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
        "message",
        PROTOCOL,
        Level.SHAPE,
        ROUTE,
        PLAIN,
        (
            *MESSAGE,
            Expectation("the message holds text, unless the length limit cut it off", _has_text),
        ),
    ),
    Probe(
        "count_tokens",
        PROTOCOL,
        Level.SHAPE,
        ROUTE + "/count_tokens",
        {"messages": PROMPT},
        (
            OK,
            Expectation("counts the input tokens", lambda answer: answer.body["input_tokens"] > 0),
        ),
        optional=True,
    ),
    Probe(
        "stream",
        PROTOCOL,
        Level.STREAM,
        ROUTE,
        STREAMED,
        (
            *STREAM,
            Expectation(
                "the deltas hold text, unless the length limit cut it off", _text_in_pieces
            ),
        ),
    ),
    Probe(
        "usage",
        PROTOCOL,
        Level.USAGE,
        ROUTE,
        PLAIN,
        (OK, Expectation("usage counts the tokens in and out", _used)),
    ),
    Probe(
        "stream_usage",
        PROTOCOL,
        Level.USAGE,
        ROUTE,
        STREAMED,
        (
            OK,
            Expectation(
                "message_start counts the input and message_delta the output", _used_in_stream
            ),
        ),
    ),
    Probe(
        "tool_use",
        PROTOCOL,
        Level.TOOL_CALLS,
        ROUTE,
        WITH_TOOL,
        (
            *MESSAGE,
            Expectation("the forced tool is used, its input an object", _called),
            Expectation(
                "the stop reason is tool_use",
                lambda answer: answer.body["stop_reason"] == "tool_use",
            ),
        ),
        directive=CALLS,
        optional=True,
    ),
    Probe(
        "stream_tool_use",
        PROTOCOL,
        Level.TOOL_CALLS,
        ROUTE,
        {**WITH_TOOL, "stream": True},
        (
            *STREAM,
            Expectation("the pieces of the input join to a JSON object", _called_in_pieces),
            Expectation(
                "message_delta stops for tool_use",
                lambda answer: (
                    _data(answer, "message_delta")[-1]["delta"]["stop_reason"] == "tool_use"
                ),
            ),
        ),
        directive=CALLS,
        optional=True,
    ),
    _refusal("unknown_parameter", {**PLAIN, "stuntllm_unknown_parameter": True}),
    _refusal("missing_max_tokens", {"messages": PROMPT}),
    _refusal("wrong_type", {"max_tokens": 1024, "messages": "Reply with the word ok."}),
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
