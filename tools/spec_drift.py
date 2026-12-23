"""The vendors' machine-readable specs against `specs/`, the samples and the streams.

It reports, per vendor:

- `spec-lacks`: a request field the vendor has and `stuntllm.specs` does not name;
- `vendor-lacks`: a field `stuntllm.specs` names and the vendor's spec does not;
- `sample-refused`: a sample answer the vendor's response schema refuses;
- `event-mock-only` and `event-vendor-only`: a stream event name on one side alone;
- `upstream-added` and `upstream-removed`: a field or an event that changed since the
  inventory kept in `tools/inventory/` was written.

A finding that is understood is listed in `tools/inventory/known.toml`, with why. The exit
status is 1 when a finding is not listed, or a listed one is no longer found, and 0 else.

The sources are fetched when it runs and never kept: OpenAI's OpenAPI file, Azure's (MIT),
Google's protos (Apache-2.0; the discovery documents state no terms), and the service models
of the installed `botocore`. Anthropic has no spec file whose terms are stated, so the diff
is with the installed `anthropic` SDK's types, which say nothing of what is required or of a
value's range, follow the API at the SDK's pace and leave out what is in beta. The inventory
holds field names and event names, and the source's revision. It needs PyYAML and jsonschema,
which the package does not:

    uv run --with pyyaml --with jsonschema python tools/spec_drift.py
    uv run --with pyyaml --with jsonschema python tools/spec_drift.py --write   # the inventory

It is run every night and never on a pull request: a vendor changing its API must not block
an unrelated change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
import types
import typing
from collections import abc
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import protos

from stuntllm.protocols.bedrock_runtime.http import STREAM_EXCEPTIONS
from stuntllm.specs import (
    Node,
    anthropic_messages,
    bedrock_converse,
    gemini_generate,
    openai_chat,
    openai_embeddings,
    openai_responses,
)
from stuntllm.testing import running

ROOT = Path(__file__).resolve().parent.parent
PROTOCOLS = ROOT / "src" / "stuntllm" / "protocols"
INVENTORY = Path(__file__).resolve().parent / "inventory"
KNOWN = INVENTORY / "known.toml"

OPENAI_URL = "https://raw.githubusercontent.com/openai/openai-openapi/main/openapi.yaml"

DEPTH = 7
"""How far down a request's fields are compared: `messages[].content[].image_url.url` is 4."""

VENDORS = ("openai", "azure", "bedrock", "gemini", "vertex", "anthropic")


@dataclass(frozen=True)
class Finding:
    """One difference. `operation` is the vendor's path or operation, `name` a field, an event
    or a sample."""

    vendor: str
    kind: str
    operation: str
    name: str
    detail: str = ""
    known: str | None = None
    """Why it is listed as known, when it is."""


@dataclass(frozen=True)
class Fields:
    """The fields of a request, as paths, and the places below which anything goes."""

    paths: frozenset[str]
    open: frozenset[str]


# --- the two sides of a request ---


def node_fields(node: Node, depth: int = DEPTH) -> Fields:
    """The paths a schema of `stuntllm.specs` names. A node that takes any value, such as
    `anything()`, is open: what the vendor has below it is not missing from the schema."""
    paths: set[str] = set()
    opened: set[str] = set()
    named: set[str] = set()

    def walk(at: Node, where: str, left: int) -> None:
        if left == 0:
            opened.add(where)
            return
        if at.either:
            for branch in at.either:
                walk(branch, where, left)
            return
        if at.branches:
            for branch in at.branches.values():
                walk(branch, where, left)
            return
        if at.fields:
            named.add(where)
        for name, child in at.fields.items():
            path = f"{where}.{name}" if where else name
            paths.add(path)
            walk(child, path, left - 1)
        if at.items is not None:
            walk(at.items, f"{where}[]", left)
        if at.additional is not None:
            walk(at.additional, f"{where}{{}}", left)
        free = at.items is None and at.additional is None and not at.fields
        if free and (dict in at.kinds or list in at.kinds):
            opened.add(where)

    walk(node, "", depth)
    # A union with a free branch and a named one is compared by its names.
    return Fields(frozenset(paths), frozenset(opened - named))


def schema_fields(
    schema: Mapping[str, Any], components: Mapping[str, Any], depth: int = DEPTH
) -> Fields:
    """The paths a JSON Schema of an OpenAPI document names."""
    paths: set[str] = set()
    opened: set[str] = set()
    named: set[str] = set()

    def walk(at: Mapping[str, Any], where: str, left: int, seen: tuple[str, ...]) -> None:
        if "$ref" in at:
            name = at["$ref"].rpartition("/")[2]
            if name in seen:
                opened.add(where)
                return
            walk(components[name], where, left, (*seen, name))
            return
        if left == 0:
            opened.add(where)
            return
        branches = [*at.get("oneOf", []), *at.get("anyOf", []), *at.get("allOf", [])]
        # An OpenAPI file made from TypeSpec names a union's members in the discriminator.
        mapped_to = at.get("discriminator", {}).get("mapping", {}).values()
        branches += [{"$ref": name} for name in mapped_to]
        for branch in branches:
            walk(branch, where, left, seen)
        properties = at.get("properties", {})
        if properties:
            named.add(where)
        for name, child in properties.items():
            path = f"{where}.{name}" if where else name
            paths.add(path)
            walk(child, path, left - 1, seen)
        if isinstance(at.get("items"), Mapping):
            walk(at["items"], f"{where}[]", left, seen)
        if isinstance(at.get("additionalProperties"), Mapping):
            walk(at["additionalProperties"], f"{where}{{}}", left, seen)
        kind = at.get("type")
        mapped = isinstance(at.get("additionalProperties"), Mapping)
        if not (branches or properties or mapped) and kind in (None, "object"):
            opened.add(where)

    walk(schema, "", depth, ())
    return Fields(frozenset(paths), frozenset(opened - named))


def shape_fields(shape: Any, depth: int = DEPTH, skip: Sequence[str] = ()) -> Fields:
    """The paths a structure of a botocore service model names, without the members `skip`
    names: the ones a request carries in its path or its headers."""
    paths: set[str] = set()
    opened: set[str] = set()

    def walk(at: Any, where: str, left: int, seen: tuple[str, ...]) -> None:
        if at.type_name == "structure":
            if at.metadata.get("document"):
                opened.add(where)
                return
            if left == 0 or at.name in seen:
                opened.add(where)
                return
            for name, child in at.members.items():
                if not where and name in skip:
                    continue
                path = f"{where}.{name}" if where else name
                paths.add(path)
                walk(child, path, left - 1, (*seen, at.name))
        elif at.type_name == "list":
            walk(at.member, f"{where}[]", left, seen)
        elif at.type_name == "map":
            walk(at.value, f"{where}{{}}", left, seen)

    walk(shape, "", depth, ())
    return Fields(frozenset(paths), frozenset(opened))


def parent_of(path: str) -> str:
    """The object a path's last name is a field of, `""` for the body itself."""
    return re.sub(r"(\[\]|\{\})+$", "", path.rpartition(".")[0])


def topmost(missing: Iterable[str]) -> list[str]:
    """The paths whose own parent is not missing too: one finding for a whole new object."""
    found = set(missing)

    def under(path: str) -> bool:
        while path := parent_of(path):
            if path in found:
                return True
        return False

    return sorted(path for path in found if not under(path))


def below_open(path: str, opened: Iterable[str]) -> bool:
    places = {re.sub(r"(\[\]|\{\})+$", "", place) for place in opened}
    while path:
        path = parent_of(path)
        if path in places:
            return True
    return "" in places


def compare_request(vendor: str, operation: str, theirs: Fields, ours: Fields) -> list[Finding]:
    """The fields one side of a request has and the other does not."""
    found = []
    for kind, has, other in (("spec-lacks", theirs, ours), ("vendor-lacks", ours, theirs)):
        missing = (p for p in has.paths - other.paths if not below_open(p, other.open))
        found += [Finding(vendor, kind, operation, path) for path in topmost(missing)]
    return found


def compare_events(
    vendor: str, operation: str, theirs: Iterable[str], ours: Iterable[str]
) -> list[Finding]:
    """The stream event names on one side only."""
    vendor_names, mock_names = set(theirs), set(ours)
    return [
        *(
            Finding(vendor, "event-mock-only", operation, name)
            for name in sorted(mock_names - vendor_names)
        ),
        *(
            Finding(vendor, "event-vendor-only", operation, name)
            for name in sorted(vendor_names - mock_names)
        ),
    ]


def compare_inventory(
    vendor: str, kept: Mapping[str, Any], now: Mapping[str, Any]
) -> list[Finding]:
    """What changed upstream since the inventory was written."""
    found = []
    for section in ("requests", "events"):
        before, after = kept.get(section, {}), now.get(section, {})
        for operation in sorted(set(before) | set(after)):
            was, is_ = set(before.get(operation, [])), set(after.get(operation, []))
            found += [
                Finding(vendor, "upstream-added", operation, name) for name in sorted(is_ - was)
            ]
            found += [
                Finding(vendor, "upstream-removed", operation, name) for name in sorted(was - is_)
            ]
    return found


# --- the samples ---


@dataclass(frozen=True)
class Answer:
    """One answer a sample holds: a body, or the events of a stream."""

    document: str
    sample: str
    method: str
    path: str
    status: int
    body: object = None
    events: tuple[tuple[str | None, object], ...] = ()


DEFAULT_PATHS = {
    "openai_chat": "/v1/chat/completions",
    "openai_responses": "/v1/responses",
    "openai_embeddings": "/v1/embeddings",
    "openai_images": "/v1/images/generations",
    "bedrock_converse": "/model/m/converse",
    "bedrock_rerank": "/rerank",
}
"""Where a sample that names no path of its own is sent, by its codec's folder."""


def answers(folders: Iterable[Path]) -> Iterator[Answer]:
    """Every answer the sample files of these codec folders hold."""
    for folder in folders:
        for file in sorted((folder / "samples").glob("*.json")):
            document = json.loads(file.read_text(encoding="utf-8"))
            named = f"{folder.name}/{file.name}"
            default = DEFAULT_PATHS.get(folder.name, "")
            for sample in document["samples"]:
                for step in sample.get("steps", [sample]):
                    request, response = step.get("request", {}), step.get("response")
                    path = request.get("path") or step.get("path") or default
                    method = request.get("method", "POST")
                    if response is not None and "body" in response:
                        yield Answer(
                            named,
                            sample["name"],
                            method,
                            path,
                            response["status"],
                            body=response["body"],
                        )
                    if "stream" in step:
                        events = tuple((e.get("event"), e.get("data")) for e in step["stream"])
                        yield Answer(named, sample["name"], method, path, 200, events=events)


def template_matches(template: str, path: str) -> bool:
    """Whether a path is one of a `/files/{file_id}` template's; a `{name}` of the sample's
    own, as a later step writes one, stands for any segment too."""
    wanted, given = template.strip("/").split("/"), path.strip("/").split("/")
    return len(wanted) == len(given) and all(
        a.startswith("{") or a == b for a, b in zip(wanted, given, strict=True)
    )


# --- OpenAI ---


class OpenAISpec:
    """OpenAI's OpenAPI document."""

    def __init__(self, document: Mapping[str, Any], revision: str) -> None:
        self.document = document
        self.revision = revision
        self.components: Mapping[str, Any] = document["components"]["schemas"]

    def operation(self, method: str, path: str) -> tuple[str, Mapping[str, Any]] | None:
        """`(template, operation)` of a path as the mock serves it, or None."""
        bare = path.removeprefix("/v1")
        found = [
            (template, methods[method.lower()])
            for template, methods in self.document["paths"].items()
            if method.lower() in methods and template_matches(template, bare)
        ]
        # A literal segment beats a parameter.
        return min(found, key=lambda one: one[0].count("{")) if found else None

    def request_fields(self, path: str) -> Fields:
        operation = self.operation("POST", path)
        if operation is None:
            raise KeyError(f"the OpenAI spec has no POST {path}")
        content = operation[1]["requestBody"]["content"]["application/json"]
        return schema_fields(content["schema"], self.components)

    def answer_schema(
        self, method: str, path: str, status: int, stream: bool
    ) -> Mapping[str, Any] | None:
        operation = self.operation(method, path)
        if operation is None:
            return None
        response = operation[1]["responses"].get(str(status), {})
        kind = "text/event-stream" if stream else "application/json"
        return response.get("content", {}).get(kind, {}).get("schema")

    def event_names(self, path: str) -> set[str]:
        """Every `type` a stream of this operation's events may carry."""
        schema = self.answer_schema("POST", path, 200, stream=True)
        names: set[str] = set()
        if schema is None:
            return names
        seen: set[str] = set()

        def walk(at: Mapping[str, Any]) -> None:
            if "$ref" in at:
                name = at["$ref"].rpartition("/")[2]
                if name not in seen:
                    seen.add(name)
                    walk(self.components[name])
                return
            for branch in (*at.get("oneOf", []), *at.get("anyOf", []), *at.get("allOf", [])):
                walk(branch)
            told = at.get("properties", {}).get("type", {})
            names.update(told.get("enum", []))
            if "const" in told:
                names.add(told["const"])

        walk(schema)
        return names

    def refusals(self, schema: Mapping[str, Any], value: object) -> list[str]:
        """What the vendor's schema refuses in a value, the first few."""
        import jsonschema

        validator = jsonschema.Draft202012Validator(
            partial({**schema, "components": {"schemas": self.components}})
        )
        errors = sorted(validator.iter_errors(value), key=lambda e: list(map(str, e.path)))
        return [f"{_where(error.path)}: {_short(error.message)}" for error in errors[:5]]


def partial(schema: Any) -> Any:
    """The schema for a part of an answer: nothing is required, and, since nothing is, a
    `oneOf` may match more than one branch. A sample holds the keys its shape test compares
    and not every key the vendor sends, so a missing one says nothing."""
    if isinstance(schema, Mapping):
        return {
            ("anyOf" if key == "oneOf" else key): partial(value)
            for key, value in schema.items()
            if not (key == "required" and isinstance(value, list))
        }
    if isinstance(schema, list):
        return [partial(value) for value in schema]
    return schema


def _where(path: Iterable[object]) -> str:
    return "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in path)


def _short(message: str) -> str:
    return message if len(message) <= 160 else message[:157] + "..."


def fetch_openai(url: str = OPENAI_URL) -> OpenAISpec:
    import yaml

    if url.startswith(("http://", "https://")):
        answer = httpx.get(url, headers={"user-agent": "spec-drift"}, timeout=120)
        answer.raise_for_status()
        raw = answer.content
    else:
        raw = Path(url).read_bytes()  # A copy fetched by other means.
    document = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return OpenAISpec(document, f"{document['info']['version']} sha256:{digest}")


OPENAI_REQUESTS: dict[str, Node] = {
    "/v1/chat/completions": openai_chat.REQUEST,
    "/v1/responses": openai_responses.REQUEST,
    "/v1/embeddings": openai_embeddings.REQUEST,
}
"""The operations whose request `stuntllm.specs` holds, by the path the mock serves."""

OPENAI_STREAMS = (
    "/v1/responses",
    "/v1/images/generations",
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
)
"""The operations whose stream names its events. Chat Completions' chunks have no names."""

OPENAI_FOLDERS = tuple(
    sorted(
        folder
        for folder in PROTOCOLS.glob("openai_*")
        if (folder / "samples").is_dir() and folder.name != "openai_compatible"
    )
)


def openai_report(spec: OpenAISpec) -> tuple[list[Finding], dict[str, Any]]:
    found: list[Finding] = []
    inventory: dict[str, Any] = {"revision": spec.revision, "requests": {}, "events": {}}
    for path, node in OPENAI_REQUESTS.items():
        theirs = spec.request_fields(path)
        inventory["requests"][path] = sorted(theirs.paths)
        found += compare_request("openai", path, theirs, node_fields(node))
    samples = list(answers(OPENAI_FOLDERS))
    sent = mock_openai_events()
    for path in OPENAI_STREAMS:
        theirs_named = spec.event_names(path)
        inventory["events"][path] = sorted(theirs_named)
        ours = set(sent.get(path, ()))
        ours.update(
            str(data["type"])
            for one in samples
            if template_matches(path, one.path)
            for _, data in one.events
            if isinstance(data, Mapping) and "type" in data
        )
        found += compare_events("openai", path, theirs_named, ours)
    for one in samples:
        label = f"{one.document}#{one.sample}"
        values = [data for _, data in one.events if data != "[DONE]"] if one.events else [one.body]
        schema = spec.answer_schema(one.method, one.path, one.status, stream=bool(one.events))
        if schema is None:
            # Errors have no schema per status in the document; a 200 without one is told.
            if one.status == 200 and spec.operation(one.method, one.path) is None:
                found.append(Finding("openai", "sample-refused", one.path, label, "no such path"))
            continue
        problems = [p for value in values for p in spec.refusals(schema, value)]
        if problems:
            found.append(
                Finding(
                    "openai",
                    "sample-refused",
                    spec.operation(one.method, one.path)[0],  # type: ignore[index]
                    label,
                    "; ".join(dict.fromkeys(problems))[:600],
                )
            )
    return found, inventory


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def _event_types(body: str) -> list[str]:
    """The `type` of every event of a server-sent stream."""
    return [
        str(json.loads(line[6:]).get("type", ""))
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def mock_openai_events() -> dict[str, set[str]]:
    """The event names the mock itself streams, asked for every kind of answer it has."""
    everything = marker(thinking="think", text="a few words", tool_calls=[{"name": "f"}])
    reasoning = {"summary": "auto"}
    asks: dict[str, list[dict[str, Any]]] = {
        "/v1/responses": [
            {"model": "m", "input": everything, "reasoning": reasoning, "stream": True},
            {"model": "m", "input": marker(fault="content_filter"), "stream": True},
            {"model": "m", "input": marker(fault="midstream", text="a few words"), "stream": True},
        ],
        "/v1/images/generations": [
            {"model": "gpt-image-1", "prompt": "p", "stream": True, "partial_images": 2},
            {"model": "gpt-image-1", "prompt": marker(fault="midstream"), "stream": True},
        ],
        "/v1/audio/speech": [
            {"model": "gpt-4o-mini-tts", "input": "a", "voice": "coral", "stream_format": "sse"}
        ],
    }
    sent: dict[str, set[str]] = {}
    with running() as mock, httpx.Client(base_url=mock.url, timeout=30) as http:
        for path, bodies in asks.items():
            for body in bodies:
                response = http.post(path, json=body)
                sent.setdefault(path, set()).update(_event_types(response.text))
        wav = (ROOT / "src/stuntllm/transports/files/audio.wav").read_bytes()
        response = http.post(
            "/v1/audio/transcriptions",
            data={"model": "gpt-4o-transcribe", "stream": "true"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        sent["/v1/audio/transcriptions"] = set(_event_types(response.text))
    for names in sent.values():
        names.discard("")
    return sent


# --- Amazon Bedrock ---

BEDROCK_REQUESTS: dict[tuple[str, str], Node] = {
    ("bedrock-runtime", "Converse"): bedrock_converse.REQUEST,
    ("bedrock-runtime", "ConverseStream"): bedrock_converse.STREAM_REQUEST,
}

BEDROCK_SERVICES = ("bedrock-runtime", "bedrock", "bedrock-agent-runtime")


class BedrockSpec:
    """botocore's service models of the Bedrock services."""

    def __init__(self) -> None:
        import botocore
        import botocore.session

        session = botocore.session.get_session()
        self.revision = f"botocore {botocore.__version__}"
        self.services = {name: session.get_service_model(name) for name in BEDROCK_SERVICES}

    def operation(self, method: str, path: str) -> tuple[str, str, Any] | None:
        """`(service, name, operation)` of a path as the mock serves it, or None."""
        found = []
        for service, model in self.services.items():
            for name in model.operation_names:
                operation = model.operation_model(name)
                template = str(operation.http["requestUri"]).partition("?")[0]
                if operation.http["method"] == method and template_matches(template, path):
                    found.append((template.count("{"), service, name, operation))
        if not found:
            return None
        _, service, name, operation = min(found, key=lambda one: one[0])
        return service, name, operation

    def request_fields(self, service: str, name: str) -> Fields:
        operation = self.services[service].operation_model(name)
        shape = operation.input_shape
        elsewhere = [
            member for member, child in shape.members.items() if child.serialization.get("location")
        ]
        return shape_fields(shape, skip=elsewhere)

    def event_names(self, service: str, name: str) -> set[str]:
        shape = self.services[service].operation_model(name).output_shape
        for member in shape.members.values():
            if member.serialization.get("eventstream"):
                return set(member.members)
        return set()


def shape_refusals(shape: Any, value: object, where: str = "$") -> list[str]:
    """What a botocore shape refuses in a decoded answer. botocore's own parser takes any
    body, so the members, the types and the enums are checked here. A sample holds a part of
    an answer, so no member is required."""
    kind = shape.type_name
    if value is None:
        return []
    if kind == "structure":
        if shape.metadata.get("document"):
            return []
        if not isinstance(value, Mapping):
            return [f"{where}: expected an object"]
        found = []
        for name, item in value.items():
            member = shape.members.get(name)
            if member is None:
                found.append(f"{where}.{name}: no member of {shape.name}")
            else:
                found += shape_refusals(member, item, f"{where}.{name}")
        return found
    if kind == "list":
        if not isinstance(value, list):
            return [f"{where}: expected a list"]
        return [
            p
            for i, item in enumerate(value)
            for p in shape_refusals(shape.member, item, f"{where}[{i}]")
        ]
    if kind == "map":
        if not isinstance(value, Mapping):
            return [f"{where}: expected an object"]
        return [
            p
            for k, item in value.items()
            for p in shape_refusals(shape.value, item, f"{where}.{k}")
        ]
    wanted: dict[str, tuple[type, ...]] = {
        "string": (str,),
        "integer": (int,),
        "long": (int,),
        "float": (int, float),
        "double": (int, float),
        "boolean": (bool,),
        "blob": (str,),
        "timestamp": (str, int, float),
    }
    if not isinstance(value, wanted.get(kind, (object,))):
        return [f"{where}: expected {kind}, got {type(value).__name__}"]
    if kind == "string" and getattr(shape, "enum", None) and value not in shape.enum:
        return [f"{where}: {value!r} is not one of {', '.join(shape.enum)}"]
    return []


def mock_converse_events() -> set[str]:
    """The event names the mock streams on `converse-stream`."""
    from botocore.eventstream import EventStreamBuffer

    signed = "AWS4-HMAC-SHA256 Credential=AKIA/20260101/us-east-1/bedrock/aws4_request, "
    signed += "SignedHeaders=host, Signature=" + "0" * 64
    names: set[str] = set()
    everything = marker(thinking="think", text="a few words", tool_calls=[{"name": "f"}])
    with running() as mock, httpx.Client(base_url=mock.url, timeout=30) as http:
        for text, thinking in ((everything, True), (marker(fault="midstream", text="ab"), False)):
            body: dict[str, Any] = {"messages": [{"role": "user", "content": [{"text": text}]}]}
            if thinking:
                body["additionalModelRequestFields"] = {
                    "thinking": {"type": "enabled", "budget_tokens": 1024}
                }
            response = http.post(
                "/model/anthropic.claude-test-v1:0/converse-stream",
                json=body,
                headers={"authorization": signed},
            )
            buffer = EventStreamBuffer()
            buffer.add_data(response.content)
            for message in buffer:
                headers = message.headers
                names.add(str(headers.get(":event-type") or headers.get(":exception-type")))
    return names


BEDROCK_FOLDERS = tuple(
    sorted(folder for folder in PROTOCOLS.glob("bedrock_*") if (folder / "samples").is_dir())
)


def bedrock_report(spec: BedrockSpec) -> tuple[list[Finding], dict[str, Any]]:
    found: list[Finding] = []
    inventory: dict[str, Any] = {"revision": spec.revision, "requests": {}, "events": {}}
    for (service, name), node in BEDROCK_REQUESTS.items():
        theirs = spec.request_fields(service, name)
        inventory["requests"][name] = sorted(theirs.paths)
        found += compare_request("bedrock", name, theirs, node_fields(node))
    named = spec.event_names("bedrock-runtime", "ConverseStream")
    inventory["events"]["ConverseStream"] = sorted(named)
    found += compare_events(
        "bedrock",
        "ConverseStream",
        named,
        # What the answers above carry, and the exception each error kind is raised as.
        mock_converse_events() | set(STREAM_EXCEPTIONS.values()),
    )
    for one in answers(BEDROCK_FOLDERS):
        operation = spec.operation(one.method, one.path)
        if operation is None or one.status != 200:
            continue
        _, name, model = operation
        if name.startswith("InvokeModel"):
            continue  # The body is the model's own: a blob to the service model.
        shape = model.output_shape
        if shape is None:
            continue
        if one.events:
            members = next(
                (m for m in shape.members.values() if m.serialization.get("eventstream")), None
            )
            if members is None:
                continue  # InvokeModel's chunks are a blob to the model.
            problems = []
            for event, data in one.events:
                member = members.members.get(event or "")
                if member is None:
                    problems.append(f"{event}: no such event")
                else:
                    problems += shape_refusals(member, data, f"$.{event}")
        else:
            problems = shape_refusals(shape, one.body)
        if problems:
            label = f"{one.document}#{one.sample}"
            found.append(
                Finding("bedrock", "sample-refused", name, label, "; ".join(problems[:5])[:600])
            )
    return found, inventory


# --- Azure OpenAI ---

AZURE_URL = (
    "https://raw.githubusercontent.com/Azure/azure-rest-api-specs/main/specification/ai/"
    "data-plane/OpenAI.v1/azure-v1-v1-generated.json"
)
"""Azure's OpenAPI file of its v1 API (MIT), generated from TypeSpec."""

AZURE_REQUESTS: dict[str, Node] = {
    "/v1/chat/completions": openai_chat.AZURE_REQUEST,
    "/v1/responses": openai_responses.REQUEST,
    "/v1/embeddings": openai_embeddings.AZURE_REQUEST,
}


def azure_path(path: str) -> str:
    """A deployment's path as the v1 API names the same operation."""
    return re.sub(r"^/openai/(deployments/[^/]+|v1)", "/v1", path.partition("?")[0])


def azure_report(spec: OpenAISpec) -> tuple[list[Finding], dict[str, Any]]:
    """The requests and the samples' answers. The file gives a stream no schema, so there
    are no event names to compare."""
    found: list[Finding] = []
    inventory: dict[str, Any] = {"revision": spec.revision, "requests": {}, "events": {}}
    for path, node in AZURE_REQUESTS.items():
        theirs = spec.request_fields(path)
        inventory["requests"][path] = sorted(theirs.paths)
        found += compare_request("azure", path, theirs, node_fields(node))
    for one in answers([PROTOCOLS / "azure_openai"]):
        path = azure_path(one.path)
        schema = spec.answer_schema(one.method, path, one.status, stream=bool(one.events))
        if schema is None:
            continue
        values = [data for _, data in one.events if data != "[DONE]"] if one.events else [one.body]
        problems = [p for value in values for p in spec.refusals(schema, value)]
        if problems:
            label = f"{one.document}#{one.sample}"
            detail = "; ".join(dict.fromkeys(problems))[:600]
            found.append(Finding("azure", "sample-refused", path, label, detail))
    return found, inventory


# --- the Gemini API and Vertex AI ---

GOOGLEAPIS_URL = "https://raw.githubusercontent.com/googleapis/googleapis/master"
"""Google's protos (Apache-2.0). The discovery documents state no terms, so they are not
read."""


@dataclass(frozen=True)
class Google:
    """One of Google's two APIs: where its protos are and which of the mock's it is."""

    package: str
    files: tuple[str, ...]
    request: Node
    folder: str
    also: tuple[str, ...] = ()
    """Further versions of the package, whose request fields the API takes too: the SDK asks
    Vertex AI for `v1beta1` by default."""


GOOGLE = {
    "gemini": Google(
        "google.ai.generativelanguage.v1beta",
        ("generative_service", "content", "safety", "citation", "retriever"),
        gemini_generate.REQUEST,
        "gemini",
    ),
    "vertex": Google(
        "google.cloud.aiplatform.v1",
        (
            "prediction_service",
            "content",
            "tool",
            "openapi",
            "types",
            "usage_metadata",
            "vertex_rag_data",
        ),
        gemini_generate.VERTEX_REQUEST,
        "vertex_ai",
        also=("google.cloud.aiplatform.v1beta1",),
    ),
}

OPAQUE = ("google.protobuf.Struct", "google.protobuf.Value", "google.protobuf.ListValue")


def fetch_protos(api: Google, base: str, package: str) -> tuple[protos.Schema, str]:
    """The API's protos read, and the revision: a digest of the files."""
    folder = package.replace(".", "/")
    sources = []
    for name in api.files:
        where = f"{base}/{folder}/{name}.proto"
        if base.startswith(("http://", "https://")):
            answer = httpx.get(where, headers={"user-agent": "spec-drift"}, timeout=120)
            answer.raise_for_status()
            sources.append(answer.text)
        else:
            sources.append(Path(where).read_text(encoding="utf-8"))
    digest = hashlib.sha256("".join(sources).encode()).hexdigest()[:12]
    return protos.parse(sources), f"googleapis {package} sha256:{digest}"


def proto_fields(schema: protos.Schema, message: str, depth: int = DEPTH) -> Fields:
    """The paths a request message names, without the fields only an answer carries. A
    message that was not read, or takes any value, is open."""
    paths: set[str] = set()
    opened: set[str] = set()

    def walk(name: str, where: str, left: int, seen: tuple[str, ...]) -> None:
        for one in schema.messages[name]:
            if one.output_only:
                continue
            path = f"{where}.{one.name}" if where else one.name
            paths.add(path)
            inner = path + ("[]" if one.repeated else "") + ("{}" if one.mapped else "")
            full = schema.resolve(one.type, one.scope)
            if full in schema.messages:
                if left == 1 or full in seen:
                    opened.add(inner)
                else:
                    walk(full, inner, left - 1, (*seen, full))
            elif one.type in OPAQUE or ("." in one.type and full is None):
                opened.add(inner)

    walk(message, "", depth, (message,))
    return Fields(frozenset(paths), frozenset(opened))


def proto_refusals(
    schema: protos.Schema, message: str, value: object, where: str = "$"
) -> list[str]:
    """What a message refuses in a decoded answer: a name that is no field, and a name that
    is no value of an enum."""
    if not isinstance(value, Mapping):
        return [f"{where}: expected an object"]
    fields = {one.name: one for one in schema.messages[message]}
    fields.update({one.proto_name: one for one in schema.messages[message]})
    found = []
    for name, item in value.items():
        one = fields.get(name)
        if one is None:
            found.append(f"{where}.{name}: no field of {message.rpartition('.')[2]}")
            continue
        full = schema.resolve(one.type, one.scope)
        items = item if one.repeated and isinstance(item, list) else [item]
        if one.mapped:
            items = list(item.values()) if isinstance(item, Mapping) else []
        for element in items:
            if full in schema.messages:
                found += proto_refusals(schema, full, element, f"{where}.{name}")
            elif (
                full in schema.enums
                and isinstance(element, str)
                and element not in schema.enums[full]
            ):
                found.append(f"{where}.{name}: {element!r} is no value of {one.type}")
    return found


def google_report(vendor: str, base: str) -> tuple[list[Finding], dict[str, Any]]:
    api = GOOGLE[vendor]
    schema, revision = fetch_protos(api, base, api.package)
    theirs = proto_fields(schema, f"{api.package}.GenerateContentRequest")
    revisions = [revision]
    for package in api.also:
        further, revision = fetch_protos(api, base, package)
        more = proto_fields(further, f"{package}.GenerateContentRequest")
        theirs = Fields(theirs.paths | more.paths, theirs.open | more.open)
        revisions.append(revision)
    inventory = {
        "revision": "; ".join(revisions),
        "requests": {"GenerateContent": sorted(theirs.paths)},
        "events": {},
    }
    found = compare_request(vendor, "GenerateContent", theirs, node_fields(api.request))
    answer = f"{api.package}.GenerateContentResponse"
    for one in answers([PROTOCOLS / api.folder]):
        if one.status != 200 or not one.path.partition("?")[0].endswith("enerateContent"):
            continue
        values = [data for _, data in one.events] if one.events else [one.body]
        if isinstance(one.body, list):
            values = one.body
        problems = [p for value in values for p in proto_refusals(schema, answer, value)]
        if problems:
            label = f"{one.document}#{one.sample}"
            detail = "; ".join(dict.fromkeys(problems))[:600]
            found.append(Finding(vendor, "sample-refused", "GenerateContent", label, detail))
    return found, inventory


# --- Anthropic ---


def _is_typed_dict(at: Any) -> bool:
    """`typing.is_typeddict` does not know `typing_extensions`' dicts, which the SDK uses."""
    return isinstance(at, type) and hasattr(at, "__required_keys__")


def typed_fields(annotation: Any, depth: int = DEPTH) -> Fields:
    """The paths the SDK's types name: its `TypedDict`s for a request, its models for what
    a request echoes back."""
    paths: set[str] = set()
    opened: set[str] = set()
    named: set[str] = set()

    def walk(at: Any, where: str, left: int, seen: tuple[type, ...]) -> None:
        at = getattr(at, "__value__", at)  # A `type X = ...` alias.
        origin = typing.get_origin(at)
        inside = typing.get_args(at)
        if origin in (typing.Annotated, typing.Required, typing.NotRequired):
            walk(inside[0], where, left, seen)
        elif origin in (typing.Union, types.UnionType):
            for branch in inside:
                walk(branch, where, left, seen)
        elif origin in (list, abc.Iterable, abc.Sequence):
            walk(inside[0], f"{where}[]", left, seen)
        elif origin in (dict, abc.Mapping) or at in (dict, object, Any):
            opened.add(where)
        elif _is_typed_dict(at) or (isinstance(at, type) and hasattr(at, "model_fields")):
            if left == 0 or at in seen:
                opened.add(where)
                return
            named.add(where)
            if _is_typed_dict(at):
                hints = typing.get_type_hints(at)
            else:
                hints = {name: one.annotation for name, one in at.model_fields.items()}
            for name, child in hints.items():
                path = f"{where}.{name}" if where else name
                paths.add(path)
                walk(child, path, left - 1, (*seen, at))

    walk(annotation, "", depth, ())
    return Fields(frozenset(paths), frozenset(opened - named))


def model_refusals(annotation: Any, value: object, where: str = "$") -> list[str]:
    """The names in a decoded answer that the SDK's models do not have. The SDK keeps what
    it does not know, so its own parser would not say."""
    at = getattr(annotation, "__value__", annotation)
    origin = typing.get_origin(at)
    inside = typing.get_args(at)
    if origin is typing.Annotated:
        return model_refusals(inside[0], value, where)
    if origin in (typing.Union, types.UnionType):
        tried = [model_refusals(branch, value, where) for branch in inside]
        # The branch the value's `type` names, else the one that fits best.
        for branch, problems in zip(inside, tried, strict=True):
            kind = getattr(branch, "model_fields", {}).get("type")
            if kind and isinstance(value, Mapping) and value.get("type") in _literals(kind):
                return problems
        fitting = [p for b, p in zip(inside, tried, strict=True) if b is not type(None)]
        return [] if value is None else min(fitting, key=len)
    if origin is list and isinstance(value, list):
        return [p for item in value for p in model_refusals(inside[0], item, f"{where}[]")]
    if isinstance(at, type) and hasattr(at, "model_fields") and isinstance(value, Mapping):
        found = []
        for name, item in value.items():
            field = at.model_fields.get(name)
            if field is None:
                found.append(f"{where}.{name}: no field of {at.__name__}")
            else:
                found += model_refusals(field.annotation, item, f"{where}.{name}")
        return found
    return []


def _literals(field: Any) -> tuple[Any, ...]:
    return typing.get_args(field.annotation)


class AnthropicSpec:
    """The types of the installed `anthropic` SDK. Anthropic publishes no spec file whose
    terms are stated, so this is what there is to compare with."""

    def __init__(self) -> None:
        import anthropic
        from anthropic import types as sdk
        from anthropic.types import message_count_tokens_params, message_create_params

        self.revision = f"anthropic {anthropic.__version__}"
        self.sdk = sdk
        create = message_create_params
        self.requests: dict[str, tuple[Any, Node]] = {
            "/v1/messages": (
                create.MessageCreateParamsNonStreaming | create.MessageCreateParamsStreaming,
                anthropic_messages.REQUEST,
            ),
            "/v1/messages/count_tokens": (
                message_count_tokens_params.MessageCountTokensParams,
                anthropic_messages.COUNT_REQUEST,
            ),
        }

    def event_names(self) -> set[str]:
        union = typing.get_args(self.sdk.RawMessageStreamEvent)[0]
        return {
            name
            for event in typing.get_args(union)
            for name in _literals(event.model_fields["type"])
        }


def mock_anthropic_events() -> set[str]:
    """The event names the mock streams on `/v1/messages`."""
    everything = marker(thinking="think", text="a few words", tool_calls=[{"name": "f"}])
    names: set[str] = set()
    with running() as mock, httpx.Client(base_url=mock.url, timeout=30) as http:
        for text, thinking in ((everything, True), (marker(fault="midstream", text="ab"), False)):
            body: dict[str, Any] = {
                "model": "claude-test",
                "max_tokens": 2048,
                "stream": True,
                "messages": [{"role": "user", "content": text}],
            }
            if thinking:
                body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
            names.update(_event_types(http.post("/v1/messages", json=body).text))
    names.discard("")
    return names


def anthropic_report(spec: AnthropicSpec) -> tuple[list[Finding], dict[str, Any]]:
    found: list[Finding] = []
    inventory: dict[str, Any] = {"revision": spec.revision, "requests": {}, "events": {}}
    for path, (annotation, node) in spec.requests.items():
        theirs = typed_fields(annotation)
        inventory["requests"][path] = sorted(theirs.paths)
        found += compare_request("anthropic", path, theirs, node_fields(node))
    named = spec.event_names()
    inventory["events"]["/v1/messages"] = sorted(named)
    found += compare_events("anthropic", "/v1/messages", named, mock_anthropic_events())
    for one in answers([PROTOCOLS / "anthropic_messages"]):
        path = one.path.partition("?")[0] or "/v1/messages"
        if one.status != 200 or not path.endswith("/messages") or one.events:
            continue
        problems = model_refusals(spec.sdk.Message, one.body)
        if problems:
            label = f"{one.document}#{one.sample}"
            detail = "; ".join(dict.fromkeys(problems))[:600]
            found.append(Finding("anthropic", "sample-refused", "/v1/messages", label, detail))
    return found, inventory


# --- the report ---


def pattern(glob: str) -> re.Pattern[str]:
    """A name of `known.toml`: `*` stands for anything, and every other character for itself."""
    return re.compile(".*".join(map(re.escape, glob.split("*"))))


def apply_known(
    findings: Sequence[Finding], entries: Sequence[Mapping[str, str]]
) -> tuple[list[Finding], list[Mapping[str, str]]]:
    """The findings with their reasons, and the entries that matched none."""
    used: set[int] = set()
    marked = []
    for finding in findings:
        for number, entry in enumerate(entries):
            if (
                entry["vendor"] == finding.vendor
                and entry["kind"] == finding.kind
                and entry["operation"] == finding.operation
                and pattern(entry["name"]).fullmatch(finding.name)
            ):
                used.add(number)
                finding = replace(finding, known=entry["reason"])
                break
        marked.append(finding)
    return marked, [entry for number, entry in enumerate(entries) if number not in used]


def read_known(path: Path = KNOWN) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return list(tomllib.loads(path.read_text(encoding="utf-8")).get("finding", []))


def report(
    findings: Sequence[Finding], stale: Sequence[Mapping[str, str]], revisions: Mapping[str, str]
) -> dict[str, Any]:
    return {
        "format": 1,
        "checked_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "revisions": dict(revisions),
        "findings": [asdict(finding) for finding in findings],
        "stale": [dict(entry) for entry in stale],
    }


def failed(document: Mapping[str, Any]) -> bool:
    return bool(document["stale"]) or any(f["known"] is None for f in document["findings"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python tools/spec_drift.py", description=__doc__)
    parser.add_argument("--vendor", choices=VENDORS, action="append", help="all by default")
    parser.add_argument("--write", action="store_true", help="rewrite the kept inventory")
    parser.add_argument("--out", type=Path, help="write the report as JSON")
    parser.add_argument(
        "--openai-url", default=OPENAI_URL, help="where the OpenAI spec is: a URL or a file"
    )
    parser.add_argument(
        "--azure-url", default=AZURE_URL, help="where Azure's OpenAPI file is: a URL or a file"
    )
    parser.add_argument(
        "--googleapis",
        default=GOOGLEAPIS_URL,
        help="where Google's protos are: a URL or a folder laid out as googleapis is",
    )
    given = parser.parse_args(argv)
    findings: list[Finding] = []
    revisions: dict[str, str] = {}
    for vendor in given.vendor or VENDORS:
        if vendor == "openai":
            found, inventory = openai_report(fetch_openai(given.openai_url))
        elif vendor == "azure":
            found, inventory = azure_report(fetch_openai(given.azure_url))
        elif vendor == "bedrock":
            found, inventory = bedrock_report(BedrockSpec())
        elif vendor == "anthropic":
            found, inventory = anthropic_report(AnthropicSpec())
        else:
            found, inventory = google_report(vendor, given.googleapis)
        revisions[vendor] = inventory["revision"]
        kept_at = INVENTORY / f"{vendor}.json"
        if given.write:
            INVENTORY.mkdir(exist_ok=True)
            kept_at.write_text(json.dumps(inventory, indent=1) + "\n", encoding="utf-8")
        else:
            kept = json.loads(kept_at.read_text(encoding="utf-8"))
            found += compare_inventory(vendor, kept, inventory)
        findings += found
    vendors = set(revisions)
    findings, stale = apply_known(findings, [e for e in read_known() if e["vendor"] in vendors])
    document = report(findings, stale, revisions)
    if given.out is not None:
        given.out.parent.mkdir(parents=True, exist_ok=True)
        given.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for finding in findings:
        if finding.known is None:
            print(
                f"{finding.vendor} {finding.kind} {finding.operation} {finding.name} "
                f"{finding.detail}".rstrip()
            )
    for entry in stale:
        print(f"stale: known.toml lists what is no longer found: {entry}")
    unlisted = sum(finding.known is None for finding in findings)
    print(
        f"spec drift: {len(findings)} findings, {len(findings) - unlisted} known, "
        f"{unlisted} new, {len(stale)} stale"
    )
    return 1 if failed(document) else 0


if __name__ == "__main__":
    sys.exit(main())
