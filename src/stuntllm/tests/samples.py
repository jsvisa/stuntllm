"""Comparing a mock's answer with a sample of the provider's documented shape.

No sample is recorded from a real provider yet: each codec's `samples/` holds the shape its
documentation shows. A shape test runs the sample's request against the mock and checks that
the answer has every key of the sample, with the same kind of value, in the same order.
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any, Final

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
        assert isinstance(mock, dict), f"{path}: an object was expected, got {type(mock).__name__}"
        for key, item in sample.items():
            assert key in mock, f"{path}.{key} is missing"
            assert_shape(mock[key], item, f"{path}.{key}", exact=key in EXACT_KEYS)
    elif isinstance(sample, list):
        assert isinstance(mock, list), f"{path}: a list was expected"
        if sample == ANY_LENGTH:
            return
        expected = f"{path}: {len(sample)} items were expected, got {len(mock)}"
        assert len(mock) == len(sample), expected
        for index, (mock_item, sample_item) in enumerate(zip(mock, sample, strict=True)):
            assert_shape(mock_item, sample_item, f"{path}[{index}]")
    else:
        kind = f"{path}: {skeleton(sample)} was expected, got {skeleton(mock)}"
        assert type(mock) is type(sample), kind
        if isinstance(sample, str) and exact:
            assert mock == sample, f"{path}: {sample!r} was expected, got {mock!r}"


def json_marker(directive: dict[str, Any]) -> str:
    """The directive as a body marker."""
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def load(package: Path, name: str) -> dict[str, Any]:
    """A codec's sample file: where it comes from, and its scenarios."""
    return json.loads((package / "samples" / f"{name}.json").read_text())


def sample_names(package: Path, name: str) -> list[str]:
    return [sample["name"] for sample in load(package, name)["samples"]]


def run_sample(
    http: httpx.Client,
    package: Path,
    name: str,
    sample_name: str,
    *,
    path: str,
    headers: dict[str, str] | None = None,
) -> None:
    """Send one sample's request, with its directive in the last user turn, and check the answer.

    A sample may name its own `path`; by default the codec's main route is used.
    """
    document = load(package, name)
    source = document["source"]
    assert source["kind"] == "documentation", source
    assert source["pinned"] is False, source
    sample = next(item for item in document["samples"] if item["name"] == sample_name)
    body = with_marker(sample["request"], sample["directive"])
    files = body.pop("files", None)
    if files is None:
        response = http.post(sample.get("path", path), json=body, headers=headers)
    else:
        response = http.post(
            sample.get("path", path),
            data=body,
            files={name: _upload(spec) for name, spec in files.items()},
            headers=headers,
        )
    expected = sample.get("response")
    if expected is not None:
        assert response.status_code == expected["status"], response.text
        for header in expected.get("headers", []):
            assert header in response.headers, f"header {header} is missing from {response.headers}"
        if "body" in expected:
            assert_shape(response.json(), expected["body"])
        if "text" in expected:
            assert response.text == expected["text"], response.text
        if "content_type" in expected:
            assert response.headers["content-type"].startswith(expected["content_type"])
        if "magic" in expected:
            assert response.content.startswith(expected["magic"].encode("latin-1"))
    if "stream" in sample:
        assert_stream_shape(response, sample["stream"])


def _upload(spec: dict[str, str]) -> tuple[str, bytes, str]:
    """A file of a multipart sample: the fixed file it names, under the name and type it gives."""
    from stuntllm.transports import samples

    found = (
        samples.audio(spec["sample"])
        if spec["sample"].startswith("audio")
        else samples.image(spec["sample"])
    )
    return (
        spec.get("filename", found.name),
        found.data,
        spec.get("content_type", found.content_type),
    )


def with_marker(request: dict[str, Any], directive: dict[str, Any]) -> dict[str, Any]:
    """The sample's request with the directive's marker in its last user turn."""
    body = copy.deepcopy(request)
    holder = body["input"] if isinstance(body.get("input"), dict) else body
    if isinstance(holder.get("converse"), dict):
        holder = holder["converse"]
    messages = holder.get("messages")
    marker = json_marker(directive)
    if isinstance(holder.get("prompt"), str):
        holder["prompt"] = f"{holder['prompt']} {marker}"
        return body
    if isinstance(holder.get("state"), str):
        holder["state"] = f"{holder['state']} {marker}"
        return body
    state = holder.get("state")
    if isinstance(state, dict) and isinstance(state.get("task"), str):
        state["task"] = f"{state['task']} {marker}"
        return body
    if isinstance(holder.get("query"), str):
        holder["query"] = f"{holder['query']} {marker}"
        return body
    if isinstance(holder.get("inputText"), str):
        holder["inputText"] = f"{holder['inputText']} {marker}"
        return body
    texts = holder.get("texts")
    if isinstance(texts, list) and texts and isinstance(texts[-1], str):
        texts[-1] = f"{texts[-1]} {marker}"
        return body
    params = holder.get("textToImageParams")
    if isinstance(params, dict) and isinstance(params.get("text"), str):
        params["text"] = f"{params['text']} {marker}"
        return body
    if _into_google(holder, marker):
        return body
    queries = holder.get("queries")
    if isinstance(queries, list) and queries and isinstance(queries[0], dict):
        text = queries[0].get("textQuery")
        if isinstance(text, dict) and isinstance(text.get("text"), str):
            text["text"] = f"{text['text']} {marker}"
            return body
    if isinstance(messages, list) and messages:
        last = messages[-1]
        content = last.get("content") if isinstance(last, dict) else None
        if isinstance(content, str):
            last["content"] = f"{content} {marker}"
            return body
        if isinstance(content, list):
            # A block takes the shape its siblings show: a typed block where the protocol
            # names block types in the block (OpenAI, Anthropic), a bare text block where
            # it does not (Bedrock's Converse, whose ContentBlock is a member union).
            typed = any(isinstance(block, dict) and "type" in block for block in content)
            block = {"type": "text", "text": marker} if typed else {"text": marker}
            last["content"] = [*content, block]
            return body
    if isinstance(messages, list):
        holder["messages"] = [*messages, {"role": "user", "content": marker}]
        return body
    if isinstance(body.get("input"), str):
        body["input"] = f"{body['input']} {marker}"
        return body
    items = body.get("input")
    if isinstance(items, list) and items:
        if isinstance(items[-1], str):
            items[-1] = f"{items[-1]} {marker}"
        else:
            body["input"] = [*items, marker]
        return body
    raise AssertionError("the sample's request has nowhere to put the marker")


def _into_google(holder: dict[str, Any], marker: str) -> bool:
    """Put the marker where the Gemini shape keeps its text; say whether it found a place.

    A conversation's last turn, the last of a batch's requests and a single `content` each keep
    it in parts; the last of `predict`'s instances is one string.
    """
    turns = holder.get("contents")
    if isinstance(turns, str):
        holder["contents"] = f"{turns} {marker}"
        return True
    if isinstance(turns, list) and turns and isinstance(turns[-1], dict):
        _add_text_part(turns[-1], marker)
        return True
    requests = holder.get("requests")
    if isinstance(requests, list) and requests and isinstance(requests[-1], dict):
        _add_text_part(requests[-1], marker)
        return True
    instances = holder.get("instances")
    if isinstance(instances, list) and instances and isinstance(instances[-1], dict):
        text = instances[-1].get("content")
        if isinstance(text, str):
            instances[-1]["content"] = f"{text} {marker}"
        return True
    if isinstance(holder.get("content"), dict):
        _add_text_part(holder, marker)
        return True
    return False


def _add_text_part(owner: dict[str, Any], marker: str) -> None:
    """A text part at the end of the owner's content, or of the owner's own parts."""
    content = owner.get("content")
    if isinstance(content, dict):
        owner = content
    parts = owner.setdefault("parts", [])
    if isinstance(parts, list):
        parts.append({"text": marker})


EVENT_STREAM_TYPE = "application/vnd.amazon.eventstream"


def sse_of(response: httpx.Response) -> list[tuple[str | None, Any]]:
    """`(event, data)` of a stream, in order: server-sent events, or the events of an AWS event
    stream with each `chunk`'s bytes decoded, as Bedrock's InvokeModel sends them."""
    if response.headers.get("content-type", "").startswith(EVENT_STREAM_TYPE):
        return aws_events_of(response.content)
    events: list[tuple[str | None, Any]] = []
    for block in response.text.split("\n\n"):
        event: str | None = None
        data: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        if data:
            joined = "\n".join(data)
            events.append((event, json.loads(joined) if joined != "[DONE]" else "[DONE]"))
    return events


def aws_events_of(data: bytes) -> list[tuple[str, Any]]:
    """`(event, payload)` of an AWS event stream, decoded with `botocore`'s decoder.

    InvokeModel's chunks each hold one Messages event in `bytes`; there the event is what is
    named, so a sample reads like Anthropic's.
    """
    from botocore.eventstream import EventStreamBuffer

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
            assert index >= 0, f"no {item['event']!r} event is left in {names}"
            assert_shape(remaining[index][1], item["data"], f"event {item['event']}")
            remaining = remaining[index + 1 :]
        return
    tail = events[len(events) - len(sample_stream) :] if len(events) >= len(sample_stream) else []
    assert len(tail) == len(sample_stream), f"the stream ended with {[e for e, _ in events]}"
    for (_, data), item in zip(tail, sample_stream, strict=True):
        assert_shape(data, item["data"], "the stream's end")
