"""Running a codec's sample against the mock and checking the answer's shape.

The samples are read by `stuntllm.probes.corpus`, so `STUNTLLM_SAMPLES` lays recorded ones
over them, and compared by `stuntllm.probes.shapes`: a shape test runs the sample's request
against the mock and checks that the answer has every key of the sample, with the same kind of
value, in the same order.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx

from stuntllm.probes.corpus import check_source, load, source_of
from stuntllm.probes.shapes import (
    ANY_LENGTH,
    assert_shape,
    assert_stream_shape,
    aws_events_of,
    skeleton,
    sse_of,
)

__all__ = [
    "ANY_LENGTH",
    "assert_shape",
    "assert_stream_shape",
    "aws_events_of",
    "check_source",
    "json_marker",
    "load",
    "run_sample",
    "sample_names",
    "skeleton",
    "source_of",
    "sse_of",
    "with_marker",
]


def json_marker(directive: dict[str, Any]) -> str:
    """The directive as a body marker."""
    return "[[stuntllm:" + json.dumps(directive) + "]]"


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
    sample = next(item for item in document["samples"] if item["name"] == sample_name)
    check_source(source_of(document, sample))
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
