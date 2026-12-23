"""The probes of OpenAI Chat Completions.

What an answer must do is read from OpenAI's API reference and from the `openai` SDK's models
of it. The SDK is imported when an expectation is checked, so that reading the probes needs
nothing beyond the package.
"""

from __future__ import annotations

import json
from typing import Any

from stuntllm.probes import Answer, Expectation, Level, Probe

PROTOCOL = "openai_chat"
ROUTE = "/v1/chat/completions"
FINISH_REASONS = ("stop", "length", "tool_calls", "content_filter", "function_call")

PROMPT = [{"role": "user", "content": "Reply with the word ok."}]
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
PLAIN = {"messages": PROMPT}
STREAMED = {"messages": PROMPT, "stream": True}
WITH_TOOL = {
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [TOOL],
    "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
}
CALLS = {"tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}], "text": ""}


def _chunks(answer: Answer) -> list[dict[str, Any]]:
    return [data for _, data in answer.events if data != "[DONE]"]


def _choices(answer: Answer) -> list[dict[str, Any]]:
    return [chunk["choices"][0] for chunk in _chunks(answer) if chunk["choices"]]


def _is_completion(answer: Answer) -> bool:
    from openai.types.chat import ChatCompletion

    ChatCompletion.model_validate(answer.body)
    return True


def _are_chunks(answer: Answer) -> bool:
    from openai.types.chat import ChatCompletionChunk

    for chunk in _chunks(answer):
        ChatCompletionChunk.model_validate(chunk)
    return bool(_chunks(answer))


def _counts(usage: dict[str, Any]) -> bool:
    given, made = usage["prompt_tokens"], usage["completion_tokens"]
    return bool(given > 0 and made >= 0 and usage["total_tokens"] == given + made)


def _is_call(call: dict[str, Any], arguments: str) -> bool:
    named = call["type"] == "function" and call["function"]["name"] == "get_weather"
    return bool(named and call["id"] and isinstance(json.loads(arguments), dict))


def _called(answer: Answer) -> bool:
    call = answer.body["choices"][0]["message"]["tool_calls"][0]
    return _is_call(call, call["function"]["arguments"])


def _called_in_pieces(answer: Answer) -> bool:
    pieces = [
        call for choice in _choices(answer) for call in choice["delta"].get("tool_calls") or []
    ]
    first = [call for call in pieces if call["index"] == 0]
    arguments = "".join(call["function"].get("arguments") or "" for call in first)
    return _is_call(first[0], arguments)


def _finishes(answer: Answer, allowed: tuple[str, ...]) -> bool:
    reasons = [choice.get("finish_reason") for choice in _choices(answer)]
    return bool(reasons) and reasons[-1] in allowed and set(reasons[:-1]) <= {None}


def _finished_once(answer: Answer) -> bool:
    return _finishes(answer, FINISH_REASONS)


def _text_in_pieces(answer: Answer) -> bool:
    """Text, unless the length limit cut the answer off before any."""
    if _finishes(answer, ("length",)):
        return True
    return bool("".join(choice["delta"].get("content") or "" for choice in _choices(answer)))


def _has_text(answer: Answer) -> bool:
    choice = answer.body["choices"][0]
    if choice["finish_reason"] == "length":
        return True
    content = choice["message"]["content"]
    return isinstance(content, str) and bool(content)


def _is_error(answer: Answer) -> bool:
    error = answer.body["error"]
    return isinstance(error["message"], str) and isinstance(error.get("type"), str)


OK = Expectation("answers 200", lambda answer: answer.status == 200)
COMPLETION = (
    OK,
    Expectation("the body is a chat completion as the openai SDK models it", _is_completion),
    Expectation(
        "the message is the assistant's",
        lambda answer: answer.body["choices"][0]["message"]["role"] == "assistant",
    ),
)
STREAM = (
    OK,
    Expectation(
        "the answer is server-sent events",
        lambda answer: answer.headers["content-type"].startswith("text/event-stream"),
    ),
    Expectation("every event is a chunk as the openai SDK models it", _are_chunks),
    Expectation("the stream ends with [DONE]", lambda answer: answer.events[-1][1] == "[DONE]"),
)


def _refused(*statuses: int) -> tuple[Expectation, ...]:
    return (
        Expectation(
            f"answers {' or '.join(map(str, statuses))}", lambda answer: answer.status in statuses
        ),
        Expectation("the body is OpenAI's error with a message and a type", _is_error),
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
        "completion",
        PROTOCOL,
        Level.SHAPE,
        ROUTE,
        PLAIN,
        (
            *COMPLETION,
            Expectation("the message holds text, unless the length limit cut it off", _has_text),
        ),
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
                "the first delta names the assistant",
                lambda answer: _choices(answer)[0]["delta"]["role"] == "assistant",
            ),
            Expectation("the last choice, and it alone, has a finish reason", _finished_once),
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
        {**STREAMED, "stream_options": {"include_usage": True}},
        (
            *STREAM,
            Expectation(
                "the chunk before [DONE] has no choice and the usage",
                lambda answer: (
                    _chunks(answer)[-1]["choices"] == [] and _counts(_chunks(answer)[-1]["usage"])
                ),
            ),
        ),
        optional=True,
    ),
    Probe(
        "tool_calls",
        PROTOCOL,
        Level.TOOL_CALLS,
        ROUTE,
        WITH_TOOL,
        (
            *COMPLETION,
            Expectation("the forced tool is called, its arguments a JSON object", _called),
            # A forced function ends with `stop` at OpenAI, and with `tool_calls` elsewhere.
            Expectation(
                "the finish reason is tool_calls or stop",
                lambda answer: answer.body["choices"][0]["finish_reason"] in ("tool_calls", "stop"),
            ),
        ),
        directive=CALLS,
        optional=True,
    ),
    Probe(
        "stream_tool_calls",
        PROTOCOL,
        Level.TOOL_CALLS,
        ROUTE,
        {**WITH_TOOL, "stream": True},
        (
            *STREAM,
            Expectation("the pieces of the call join to the forced tool's", _called_in_pieces),
            Expectation(
                "the last choice, and it alone, ends the call with tool_calls or stop",
                lambda answer: _finishes(answer, ("tool_calls", "stop")),
            ),
        ),
        directive=CALLS,
        optional=True,
    ),
    _refusal("unknown_parameter", {**PLAIN, "stuntllm_unknown_parameter": True}),
    _refusal("missing_messages", {}),
    _refusal("wrong_type", {"messages": "Reply with the word ok."}),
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
