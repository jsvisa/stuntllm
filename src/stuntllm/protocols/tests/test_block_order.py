"""`blocks`: every text codec answers the blocks in the order the test lists them.

One directive goes to every text protocol, with a tool call, a text, another tool call and
another text. Each answers in its own shape, and the order survives each shape, in a body and
in a stream.

One shape cannot hold the whole order. A Chat Completions message keeps its text in one field
and its tool calls in another, so there, and wherever Azure OpenAI and the OpenAI-compatible
providers use that message, the texts keep their order and the calls theirs.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from stuntllm.tests import samples

FIRST = {"type": "tool_call", "name": "first", "input": {"n": 1}}
SECOND = {"type": "tool_call", "name": "second", "input": {"n": 2}}
BLOCKS = [FIRST, {"type": "text", "text": "between"}, SECOND, {"type": "text", "text": "last"}]
MARK = "[[stuntllm:" + json.dumps({"blocks": BLOCKS}) + "]]"
INTERLEAVED = ["call", "text", "call", "text"]
SPLIT = ["betweenlast", "first", "second"]
IN_TWO_FIELDS = ["text", "call", "call"]

SIGNED = {
    "Authorization": (
        "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "a1" * 32
    )
}

Events = list[tuple[str | None, Any]]
Order = Callable[[Any], list[str]]


# --- the request of each protocol ---


def anthropic(mark: str) -> dict[str, Any]:
    return {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": f"hi {mark}"}]}


def chat(mark: str) -> dict[str, Any]:
    return {"model": "m", "messages": [{"role": "user", "content": f"hi {mark}"}]}


def responses(mark: str) -> dict[str, Any]:
    return {"model": "m", "input": f"hi {mark}"}


def converse(mark: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": [{"text": f"hi {mark}"}]}]}


def invoke(mark: str) -> dict[str, Any]:
    body = anthropic(mark)
    body.pop("model")
    return {"anthropic_version": "bedrock-2023-05-31", **body}


def google(mark: str) -> dict[str, Any]:
    return {"contents": [{"role": "user", "parts": [{"text": f"hi {mark}"}]}]}


# --- what the order is in a body ---


def anthropic_body(answer: dict[str, Any]) -> list[str]:
    kinds = {"tool_use": "call", "text": "text"}
    return [kinds[block["type"]] for block in answer["content"]]


def chat_body(answer: dict[str, Any]) -> list[str]:
    message = answer["choices"][0]["message"]
    return [message["content"], *(call["function"]["name"] for call in message["tool_calls"])]


def responses_body(answer: dict[str, Any]) -> list[str]:
    kinds = {"function_call": "call", "message": "text"}
    return [kinds[item["type"]] for item in answer["output"]]


def google_body(answer: dict[str, Any]) -> list[str]:
    return [_part_kind(part) for part in answer["candidates"][0]["content"]["parts"]]


def _part_kind(part: dict[str, Any]) -> str:
    return "call" if "functionCall" in part else "text"


def converse_body(answer: dict[str, Any]) -> list[str]:
    return [
        "call" if "toolUse" in block else "text" for block in answer["output"]["message"]["content"]
    ]


# --- and in a stream ---


def anthropic_stream(events: Events) -> list[str]:
    """Each block opens with an event that says what it is."""
    kinds = {"tool_use": "call", "text": "text"}
    return [
        kinds[data["content_block"]["type"]]
        for name, data in events
        if name == "content_block_start"
    ]


def chat_stream(events: Events) -> list[str]:
    """The texts arrive before the calls, as the message keeps them."""
    order: list[str] = []
    for _, data in events:
        if not isinstance(data, dict):  # the stream ends with a `[DONE]` line
            continue
        delta = data["choices"][0]["delta"] if data.get("choices") else {}
        if delta.get("content") and "text" not in order:
            order.append("text")
        order.extend(
            "call" for call in delta.get("tool_calls") or [] if call["function"].get("name")
        )
    return order


def responses_stream(events: Events) -> list[str]:
    """Each item is announced when it is added, in the order of the output."""
    kinds = {"function_call": "call", "message": "text"}
    return [
        kinds[data["item"]["type"]] for name, data in events if name == "response.output_item.added"
    ]


def google_stream(events: Events) -> list[str]:
    """A text arrives in parts: one kind in a row is one block."""
    kinds = [
        _part_kind(part)
        for _, data in events
        for candidate in data.get("candidates") or []
        for part in candidate["content"]["parts"]
    ]
    return [kind for at, kind in enumerate(kinds) if at == 0 or kind != kinds[at - 1]]


def converse_stream(events: Events) -> list[str]:
    """Each block's first delta says what the block is: text, or a tool use's input."""
    order: list[str] = []
    seen: set[int] = set()
    for name, data in events:
        if name != "contentBlockDelta" or data["contentBlockIndex"] in seen:
            continue
        seen.add(data["contentBlockIndex"])
        order.append("text" if "text" in data["delta"] else "call")
    return order


@dataclass(frozen=True)
class Shape:
    """One protocol: its request, and where the order shows in its answer and its stream."""

    name: str
    body: Callable[[str], dict[str, Any]]
    path: str
    in_body: Order
    stream_path: str
    in_stream: Order
    headers: dict[str, str] = field(default_factory=dict)
    flagged: bool = False
    """Whether the request says with `stream: true` that it wants a stream."""
    split: bool = False
    """Whether the shape keeps text and calls in two fields."""

    def stream_body(self) -> dict[str, Any]:
        body = self.body(MARK)
        if self.flagged:
            body["stream"] = True
        return body


AZURE_CHAT = "/openai/deployments/dep/chat/completions?api-version=2024-10-21"
GOOGLE_MODEL = "/v1/projects/p/locations/us-central1/publishers/google/models/gemini-test"
GOOGLE = f"{GOOGLE_MODEL}:generateContent"
GOOGLE_STREAM = f"{GOOGLE_MODEL}:streamGenerateContent?alt=sse"
GEMINI = "/v1beta/models/gemini-test:generateContent"
GEMINI_STREAM = "/v1beta/models/gemini-test:streamGenerateContent?alt=sse"

SHAPES = [
    Shape(
        "anthropic",
        anthropic,
        "/v1/messages",
        anthropic_body,
        "/v1/messages",
        anthropic_stream,
        flagged=True,
    ),
    Shape(
        "chat",
        chat,
        "/v1/chat/completions",
        chat_body,
        "/v1/chat/completions",
        chat_stream,
        flagged=True,
        split=True,
    ),
    Shape(
        "responses",
        responses,
        "/v1/responses",
        responses_body,
        "/v1/responses",
        responses_stream,
        flagged=True,
    ),
    Shape(
        "converse",
        converse,
        "/model/test/converse",
        converse_body,
        "/model/test/converse-stream",
        converse_stream,
        headers=SIGNED,
    ),
    Shape(
        "invoke",
        invoke,
        "/model/test/invoke",
        anthropic_body,
        "/model/test/invoke-with-response-stream",
        anthropic_stream,
        headers=SIGNED,
    ),
    Shape("azure", chat, AZURE_CHAT, chat_body, AZURE_CHAT, chat_stream, flagged=True, split=True),
    Shape(
        "deepseek",
        chat,
        "/deepseek/chat/completions",
        chat_body,
        "/deepseek/chat/completions",
        chat_stream,
        flagged=True,
        split=True,
    ),
    Shape("gemini", google, GEMINI, google_body, GEMINI_STREAM, google_stream),
    Shape("vertex", google, GOOGLE, google_body, GOOGLE_STREAM, google_stream),
]


def stream_events(
    http: httpx.Client, path: str, body: dict[str, Any], headers: dict[str, str]
) -> Events:
    """The events of a stream, as `(name, data)`: server-sent events or AWS event stream."""
    with http.stream("POST", path, json=body, headers=headers) as response:
        assert response.status_code == 200, response.read()
        response.read()
    return samples.sse_of(response)


@pytest.mark.parametrize("shape", SHAPES, ids=[shape.name for shape in SHAPES])
def test_the_blocks_keep_their_order_in_a_body(http: httpx.Client, shape: Shape) -> None:
    response = http.post(shape.path, json=shape.body(MARK), headers=shape.headers)
    assert response.status_code == 200, response.text
    assert shape.in_body(response.json()) == (SPLIT if shape.split else INTERLEAVED)


@pytest.mark.parametrize("shape", SHAPES, ids=[shape.name for shape in SHAPES])
def test_the_blocks_keep_their_order_in_a_stream(http: httpx.Client, shape: Shape) -> None:
    events = stream_events(http, shape.stream_path, shape.stream_body(), shape.headers)
    assert shape.in_stream(events) == (IN_TWO_FIELDS if shape.split else INTERLEAVED)


def test_what_each_block_carries_survives_too(http: httpx.Client) -> None:
    answer = http.post("/v1/messages", json=anthropic(MARK)).json()
    calls = [block for block in answer["content"] if block["type"] == "tool_use"]
    assert [(block["name"], block["input"]) for block in calls] == [
        ("first", {"n": 1}),
        ("second", {"n": 2}),
    ]
    texts = [block["text"] for block in answer["content"] if block["type"] == "text"]
    assert texts == ["between", "last"]


def test_a_gemini_stream_as_an_array_keeps_the_order_too(http: httpx.Client) -> None:
    array = http.post("/v1beta/models/gemini-test:streamGenerateContent", json=google(MARK)).json()
    assert google_stream([(None, chunk) for chunk in array]) == INTERLEAVED
