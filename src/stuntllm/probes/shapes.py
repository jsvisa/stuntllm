"""Comparing an answer with a sample's shape: its keys, the kinds of its values, a stream's
events and their order.
"""

from __future__ import annotations

import base64
import json
import re
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    import httpx

EXACT_KEYS = {
    "type",
    "role",
    "object",
    "stop_reason",
    "finish_reason",
    "stopReason",
    "finishReason",
    "blockReason",
}
"""String values under these keys are not placeholders: the mock must send the same."""

ANY_LENGTH: Final = ["<any length>"]
"""How a sample writes a list whose length the model decides, such as a vector's."""


class ShapeError(AssertionError):
    """An answer that does not have a sample's shape."""


def _require(holds: bool, problem: str) -> None:
    if not holds:
        raise ShapeError(problem)


def skeleton(value: object) -> object:
    """The shape of a JSON value: its keys, the kinds of its values, a list by its items."""
    if isinstance(value, dict):
        return {key: skeleton(item) for key, item in value.items()}
    if isinstance(value, list):
        return [skeleton(item) for item in value]
    return type(value).__name__


def assert_shape(mock: object, sample: object, path: str = "$", *, exact: bool = False) -> None:
    """`mock` has every key of `sample` with the same kind of value; lists pair up in order.

    Keys the mock has beyond the sample's are fine: a provider sends more or fewer optional
    fields depending on the model. Other strings in the sample are placeholders. A list written
    as `ANY_LENGTH` is only checked to be a list: its length is the model's to decide.
    """
    if isinstance(sample, dict):
        if not isinstance(mock, dict):
            raise ShapeError(f"{path}: an object was expected, got {type(mock).__name__}")
        for key, item in sample.items():
            _require(key in mock, f"{path}.{key} is missing")
            assert_shape(mock[key], item, f"{path}.{key}", exact=key in EXACT_KEYS)
    elif isinstance(sample, list):
        if not isinstance(mock, list):
            raise ShapeError(f"{path}: a list was expected")
        if sample == ANY_LENGTH:
            return
        expected = f"{path}: {len(sample)} items were expected, got {len(mock)}"
        _require(len(mock) == len(sample), expected)
        for index, (mock_item, sample_item) in enumerate(zip(mock, sample, strict=True)):
            assert_shape(mock_item, sample_item, f"{path}[{index}]")
    else:
        kind = f"{path}: {skeleton(sample)} was expected, got {skeleton(mock)}"
        _require(type(mock) is type(sample), kind)
        if isinstance(sample, str) and exact:
            _require(mock == sample, f"{path}: {sample!r} was expected, got {mock!r}")


EXACT_VALUES = ("status", "processing_status", "done", "type", "deleted")
"""Keys whose value in a step's sample is the value the mock must send, wherever it is."""


def assert_exact(mock: object, shape: object, path: str = "$") -> None:
    """The keys in `EXACT_VALUES` hold in the answer exactly what the sample says."""
    if isinstance(shape, dict) and isinstance(mock, dict):
        for key, value in shape.items():
            if key in EXACT_VALUES:
                problem = f"{path}.{key}: {value!r} was expected, got {mock.get(key)!r}"
                _require(mock.get(key) == value, problem)
            assert_exact(mock.get(key), value, f"{path}.{key}")
    elif isinstance(shape, list) and isinstance(mock, list):
        for index, (item, expected) in enumerate(zip(mock, shape, strict=True)):
            assert_exact(item, expected, f"{path}[{index}]")


EVENT_STREAM_TYPE = "application/vnd.amazon.eventstream"


def sse_of(response: httpx.Response) -> list[tuple[str | None, Any]]:
    """`(event, data)` of a stream, in order: server-sent events, or the events of an AWS event
    stream with each `chunk`'s bytes decoded, as Bedrock's InvokeModel sends them."""
    if response.headers.get("content-type", "").startswith(EVENT_STREAM_TYPE):
        return list(aws_events_of(response.content))
    return server_sent_events(response.text)


def server_sent_events(text: str) -> list[tuple[str | None, Any]]:
    """The events of a `text/event-stream`, read as the HTML standard reads it: a line ends in
    CR, LF or CRLF, one space may follow a field's colon, an event's `data` lines are joined,
    and a blank line ends the event, so what follows the last one is no event.

    Raises `ValueError` for an event whose data is neither JSON nor `[DONE]`.
    """
    events: list[tuple[str | None, Any]] = []
    event: str | None = None
    data: list[str] = []
    for line in re.split("\r\n|\r|\n", text.removeprefix("\ufeff")):
        if line:
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if name == "event":
                event = value
            elif name == "data":
                data.append(value)
            continue
        if data:
            joined = "\n".join(data)
            events.append((event, json.loads(joined) if joined != "[DONE]" else "[DONE]"))
        event, data = None, []
    return events


def aws_events_of(data: bytes) -> list[tuple[str, Any]]:
    """`(event, payload)` of an AWS event stream, decoded with `botocore`'s decoder.

    InvokeModel's chunks each hold one Messages event in `bytes`; there the event is what is
    named, so a sample reads like Anthropic's.
    """
    from botocore.eventstream import EventStreamBuffer  # type: ignore[import-untyped]

    buffer = EventStreamBuffer()
    buffer.add_data(data)
    events: list[tuple[str, Any]] = []
    for message in buffer:
        payload: Any = json.loads(message.payload) if message.payload else {}
        name = str(message.headers.get(":event-type") or message.headers.get(":exception-type"))
        if name == "chunk" and isinstance(payload.get("bytes"), str):
            payload = json.loads(base64.b64decode(payload["bytes"]))
            name = str(payload.get("type", "chunk"))
        events.append((name, payload))
    return events


def assert_stream_shape(response: httpx.Response, sample_stream: list[dict[str, Any]]) -> None:
    """A stream sends the sample's events, each with the sample's keys.

    When the sample's events are named, they have to appear in the stream in the sample's
    order, and whatever the stream sends between them or around them is free. When they are
    not named (OpenAI's Chat Completions sends `data:` lines only), the sample is the end of
    the stream, event for event.
    """
    events = sse_of(response)
    if any(item["event"] is not None for item in sample_stream):
        remaining = list(events)
        for item in sample_stream:
            index = next(
                (at for at, (event, _) in enumerate(remaining) if event == item["event"]),
                -1,
            )
            names = [event for event, _ in remaining]
            _require(index >= 0, f"no {item['event']!r} event is left in {names}")
            assert_shape(remaining[index][1], item["data"], f"event {item['event']}")
            remaining = remaining[index + 1 :]
        return
    if any(item.get("repeats") for item in sample_stream):
        _assert_whole_stream(events, sample_stream)
        return
    tail = events[len(events) - len(sample_stream) :] if len(events) >= len(sample_stream) else []
    _require(len(tail) == len(sample_stream), f"the stream ended with {[e for e, _ in events]}")
    for (_, data), item in zip(tail, sample_stream, strict=True):
        assert_shape(data, item["data"], "the stream's end")


def _assert_whole_stream(
    events: list[tuple[str | None, Any]], sample_stream: list[dict[str, Any]]
) -> None:
    """A recorded stream of unnamed events, from its first to its last: an item marked
    `repeats` stands for one event or more of its shape, since how many the model sends is
    not the protocol's."""
    at = 0
    for item in sample_stream:
        _require(at < len(events), f"the stream ended before {item['data']!r}")
        assert_shape(events[at][1], item["data"], f"event {at}")
        at += 1
        while item.get("repeats") and at < len(events) and _fits(events[at][1], item["data"]):
            at += 1
    _require(at == len(events), f"{len(events) - at} events follow the sample's last")


def _fits(mock: object, sample: object) -> bool:
    try:
        assert_shape(mock, sample)
    except ShapeError:
        return False
    return True
