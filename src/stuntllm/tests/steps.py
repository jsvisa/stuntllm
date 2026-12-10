"""Running a codec's sample of a multi-step flow against the mock: upload, create, poll, fetch.

A sample here is a list of steps where `samples.run_sample` runs one request. Each step sends
its request and checks the answer against the documented shape the same way. A later step names
an earlier answer's field as `{name}`: the id of a batch, the id of its output file. The field
is read from the latest answer that has it, also inside the answer: `{response.videos.0.uri}`
is the `uri` of the first of a response's `videos`.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from stuntllm.tests import samples

EXACT = ("status", "processing_status", "done", "type", "deleted")
"""Keys whose value in a sample is the value the mock must send, wherever it is in the body."""

FIELDS = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z0-9_]+)*)\}")


def names(package: Path, document: str) -> list[str]:
    return [sample["name"] for sample in samples.load(package, document)["samples"]]


def run(
    http: httpx.Client,
    package: Path,
    document: str,
    name: str,
    *,
    headers: dict[str, str] | None = None,
) -> None:
    """Send each step of one sample, with its directive in the `x-stuntllm` header, and check
    what each step is answered."""
    source = samples.load(package, document)["source"]
    assert source["kind"] == "documentation", source
    assert source["pinned"] is False, source
    sample = next(
        item for item in samples.load(package, document)["samples"] if item["name"] == name
    )
    known: dict[str, Any] = {}
    for step in sample["steps"]:
        known = _step(http, step, known, dict(headers or {}))


def _step(http: httpx.Client, step: dict[str, Any], known: dict[str, Any], headers: dict) -> dict:
    request = _fill(step["request"], known)
    directive = step.get("directive", {})
    if directive:
        headers = {"x-stuntllm": json.dumps(directive), **headers}
    method, path = request["method"], request["path"]
    options: dict[str, Any] = {"headers": headers, "params": request.get("params")}
    if "upload" in request:
        # An upload names the part its file goes in: `file` unless the sample says another.
        upload = request["upload"]
        options["files"] = {upload.get("part", "file"): _file_of(upload)}
        options["data"] = upload.get("fields", {})
    elif "form" in request:
        # A form with no file in it is still multipart: each field is a part with no filename.
        options["files"] = {name: (None, value) for name, value in request["form"].items()}
    elif "json" in request:
        options["json"] = request["json"]
    response = http.request(method, path, **options)
    expected = step.get("response")
    if expected is None:
        return known
    assert response.status_code == expected["status"], response.text
    for header in expected.get("headers", []):
        assert header in response.headers, f"header {header} is missing from {response.headers}"
    if "content_type" in expected:
        assert response.headers["content-type"].startswith(expected["content_type"]), (
            response.headers
        )
    if "body" in expected:
        body = response.json()
        samples.assert_shape(body, expected["body"])
        assert_exact(body, expected["body"])
        if isinstance(body, dict):
            return {**known, **body}
    if "lines" in expected:
        lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        assert len(lines) == len(expected["lines"]), (
            f"{len(lines)} lines, expected {len(expected['lines'])}"
        )
        for line, shape in zip(lines, expected["lines"], strict=True):
            samples.assert_shape(line, shape)
            assert_exact(line, shape)
    return known


def assert_exact(mock: object, shape: object, path: str = "$") -> None:
    """The keys in `EXACT_KEYS` hold in the mock exactly what the sample says."""
    if isinstance(shape, dict) and isinstance(mock, dict):
        for key, value in shape.items():
            if key in EXACT:
                assert mock.get(key) == value, (
                    f"{path}.{key}: {value!r} was expected, got {mock.get(key)!r}"
                )
            assert_exact(mock.get(key), value, f"{path}.{key}")
    elif isinstance(shape, list) and isinstance(mock, list):
        for index, (item, expected) in enumerate(zip(mock, shape, strict=True)):
            assert_exact(item, expected, f"{path}[{index}]")


def _fill(value: Any, known: Mapping[str, Any]) -> Any:
    """Put the fields of earlier answers where a request names them as `{name}`."""
    if isinstance(value, str):
        return FIELDS.sub(lambda match: str(_at(known, match.group(1))), value)
    if isinstance(value, dict):
        return {key: _fill(item, known) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, known) for item in value]
    return value


def _at(known: Mapping[str, Any], path: str) -> Any:
    """The value a dotted path names in what the earlier answers said: down through objects,
    and into a list by its index."""
    value: Any = known
    for part in path.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def _file_of(upload: dict[str, Any]) -> tuple[str, io.BytesIO, str]:
    """A sample's upload as `httpx` takes a file: its name, its content and its type. The
    content is text, or a list of JSON values that becomes one JSON line each."""
    content = upload["content"]
    if isinstance(content, list):
        data = "".join(json.dumps(item) + "\n" for item in content).encode()
    else:
        data = content.encode() if isinstance(content, str) else bytes(content)
    name = upload.get("filename", "file")
    return name, io.BytesIO(data), upload.get("content_type", "application/octet-stream")
