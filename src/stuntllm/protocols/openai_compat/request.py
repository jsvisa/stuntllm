"""Reading an OpenAI-shaped request, shared by the protocols that use the shape."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field

from stuntllm.core import jsonio
from stuntllm.core.directives import last_turn, strings_of
from stuntllm.core.plan import CacheStyle, PromptPart, ReasoningRequest, RequestDescription

TURN_ROLES = ("user", "tool")
"""In Chat Completions a tool's result is a message of its own role, after the user's turn."""


def model_of(body: Mapping[str, Any]) -> str:
    model = body.get("model")
    return model if isinstance(model, str) else ""


def chat_turn(body: Mapping[str, Any]) -> object | None:
    """Where a body marker may sit in Chat Completions: the last user or tool message."""
    return last_turn(body.get("messages"), TURN_ROLES)


def last_string(value: object) -> object | None:
    """The last string in a JSON value, where a body marker may sit when there are no messages."""
    found = list(strings_of(value))
    return found[-1] if found else None


def chat_description(protocol: str, operation: str, body: Mapping[str, Any]) -> RequestDescription:
    """The common description of a Chat Completions request.

    A body marker may sit in the last user or tool message, or else in a `metadata` field.
    A stream carries its usage only when the request asks for it with `include_usage`.
    """
    options = body.get("stream_options")
    include_usage = isinstance(options, Mapping) and bool(options.get("include_usage"))
    return RequestDescription(
        protocol=protocol,
        operation=operation,
        model=model_of(body),
        stream=bool(body.get("stream")),
        include_usage=include_usage,
        prompt=chat_prompt(body),
        cache_style=CacheStyle.PREFIX,
        body_markers=(chat_turn(body), body.get("metadata")),
    )


RESPONSE_FIELDS = (
    "instructions",
    "max_output_tokens",
    "metadata",
    "parallel_tool_calls",
    "reasoning",
    "temperature",
    "text",
    "tool_choice",
    "tools",
    "top_p",
    "truncation",
    "user",
)
"""The request parameters a Response object repeats."""


class ResponsesRequest(RequestDescription):
    """A Responses request, with the parameters its answer repeats."""

    echo: dict[str, Any] = Field(default_factory=dict)
    previous_response_id: str | None = None
    store: bool = True
    """Whether the Response is to be kept; the API's default is true."""


def responses_turn(body: Mapping[str, Any]) -> object | None:
    """Where a body marker may sit in Responses: the last user message or function call output."""
    items = body.get("input")
    if isinstance(items, str):
        return items
    if isinstance(items, list):
        for item in reversed(items):
            if isinstance(item, str):
                return item
            if isinstance(item, Mapping) and (
                item.get("role") == "user" or item.get("type") == "function_call_output"
            ):
                return item
    return None


def responses_description(
    protocol: str, operation: str, body: Mapping[str, Any]
) -> ResponsesRequest:
    """The common description of a Responses request.

    A reasoning model always reports its reasoning, so a thinking block is answered whenever the
    directive sets one; its text goes into the summary only when the request asked for one.
    """
    reasoning = body.get("reasoning")
    summary = isinstance(reasoning, Mapping) and bool(reasoning.get("summary"))
    echo = {field: body[field] for field in RESPONSE_FIELDS if field in body}
    previous = body.get("previous_response_id")
    return ResponsesRequest(
        protocol=protocol,
        operation=operation,
        model=model_of(body),
        stream=bool(body.get("stream")),
        reasoning=ReasoningRequest(enabled=True, summary=summary),
        prompt=responses_prompt(body),
        cache_style=CacheStyle.PREFIX,
        body_markers=(responses_turn(body), body.get("metadata")),
        echo=echo,
        previous_response_id=previous if isinstance(previous, str) else None,
        store=body.get("store") is not False,
    )


DEFAULT_DIMENSIONS = 1536
ENCODING_FORMATS = ("float", "base64")


class EmbeddingsRequest(RequestDescription):
    """An Embeddings request: how many inputs there are, and the vectors asked for."""

    inputs: int = 1
    dimensions: int = DEFAULT_DIMENSIONS
    encoding_format: str = "float"


def embeddings_description(
    protocol: str, operation: str, body: Mapping[str, Any]
) -> EmbeddingsRequest:
    """The common description of an Embeddings request.

    There are no messages: a body marker may sit in the last of the input strings, or else in a
    `metadata` field.
    """
    raw = body.get("input")
    inputs = 1 if isinstance(raw, str) else len(raw) if isinstance(raw, list) and raw else 1
    dimensions = body.get("dimensions")
    if isinstance(dimensions, float) and dimensions.is_integer():
        dimensions = int(dimensions)
    encoding_format = body.get("encoding_format")
    return EmbeddingsRequest(
        protocol=protocol,
        operation=operation,
        model=model_of(body),
        body_markers=(last_string(raw), body.get("metadata")),
        inputs=inputs,
        dimensions=dimensions
        if isinstance(dimensions, int) and dimensions > 0
        else DEFAULT_DIMENSIONS,
        encoding_format=encoding_format if encoding_format in ENCODING_FORMATS else "float",
    )


def chat_prompt(body: Mapping[str, Any]) -> tuple[PromptPart, ...]:
    """The prompt as OpenAI's prefix cache sees it: tools, then the conversation, in order."""
    prompt = jsonio.canonical([body.get("tools") or [], body.get("messages") or []])
    return (PromptPart(text=prompt),)


def responses_prompt(body: Mapping[str, Any]) -> tuple[PromptPart, ...]:
    """The prompt as OpenAI's prefix cache sees it: tools, the instructions, then the input."""
    raw = body.get("input")
    items = raw if isinstance(raw, list) else [{"role": "user", "content": raw}]
    prompt = jsonio.canonical([body.get("tools") or [], body.get("instructions") or "", items])
    return (PromptPart(text=prompt),)
