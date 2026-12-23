"""`tools/spec_drift.py`: how two sides are compared, on specs made for the test. Nothing here
fetches anything: the real diff runs at night, and never on a pull request."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from stuntllm.results import drift
from stuntllm.specs import anything, array, mapping, string

TOOL = Path(__file__).resolve().parents[3] / "tools" / "spec_drift.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("spec_drift", TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if not TOOL.exists():
    pytest.skip("the tools are not in this copy of the source", allow_module_level=True)
spec_drift = load()

SPEC = mapping(
    {
        "model": string(),
        "messages": array(mapping({"role": string(), "gone": string()})),
        "metadata": anything(),
    }
)

THEIRS = {
    "type": "object",
    "properties": {
        "model": {"type": "string"},
        "messages": {"type": "array", "items": {"$ref": "#/components/schemas/Message"}},
        "metadata": {"type": "object", "properties": {"deep": {"type": "string"}}},
        "added": {"type": "object", "properties": {"below": {"type": "string"}}},
    },
}

COMPONENTS = {
    "Message": {"anyOf": [{"type": "object", "properties": {"role": {}, "name": {}}}]},
}


def test_a_field_on_one_side_is_reported_once_at_its_top() -> None:
    found = spec_drift.compare_request(
        "openai",
        "/v1/x",
        spec_drift.schema_fields(THEIRS, COMPONENTS),
        spec_drift.node_fields(SPEC),
    )
    assert [(one.kind, one.name) for one in found] == [
        ("spec-lacks", "added"),
        ("spec-lacks", "messages[].name"),
        ("vendor-lacks", "messages[].gone"),
    ]


def test_events_on_one_side_are_reported() -> None:
    found = spec_drift.compare_events("openai", "/v1/x", ["a", "b"], ["b", "c"])
    assert [(one.kind, one.name) for one in found] == [
        ("event-mock-only", "c"),
        ("event-vendor-only", "a"),
    ]


def test_a_known_finding_has_its_reason_and_an_entry_that_matches_nothing_is_stale() -> None:
    found = spec_drift.compare_events("openai", "/v1/x", ["response.audio.delta"], [])
    entry = {"vendor": "openai", "kind": "event-vendor-only", "operation": "/v1/x"}
    known = [
        {**entry, "name": "response.audio.*", "reason": "no audio"},
        {**entry, "name": "other", "reason": "long gone"},
    ]
    marked, stale = spec_drift.apply_known(found, known)
    assert [one.known for one in marked] == ["no audio"]
    assert [one["name"] for one in stale] == ["other"]
    document = spec_drift.report(marked, [], {"openai": "1"})
    assert not spec_drift.failed(document)
    assert spec_drift.failed(spec_drift.report(marked, stale, {}))
    assert spec_drift.failed(spec_drift.report(found, [], {}))
    # The site reads what the tool writes.
    assert drift.Report.model_validate_json(json.dumps(document)).findings[0].known == "no audio"


def test_a_change_since_the_inventory_is_reported() -> None:
    kept = {"requests": {"/v1/x": ["a", "b"]}, "events": {}}
    now = {"requests": {"/v1/x": ["b", "c"]}, "events": {}}
    found = spec_drift.compare_inventory("openai", kept, now)
    assert [(one.kind, one.name) for one in found] == [
        ("upstream-added", "c"),
        ("upstream-removed", "a"),
    ]


def test_a_sample_is_held_to_the_types_and_not_to_what_it_leaves_out() -> None:
    document = {
        "paths": {},
        "components": {
            "schemas": {
                "Answer": {
                    "type": "object",
                    "required": ["id", "n"],
                    "properties": {"id": {"type": "string"}, "n": {"type": "integer"}},
                }
            }
        },
    }
    spec = spec_drift.OpenAISpec(document, "test")
    schema = {"$ref": "#/components/schemas/Answer"}
    assert spec.refusals(schema, {"id": "a"}) == []
    assert spec.refusals(schema, {"n": "one"}) == ["$.n: 'one' is not of type 'integer'"]


def test_a_botocore_shape_refuses_a_member_it_has_not() -> None:
    bedrock = spec_drift.BedrockSpec()
    shape = bedrock.operation("POST", "/model/m/converse")[2].output_shape
    assert spec_drift.shape_refusals(shape, {"stopReason": "end_turn"}) == []
    assert spec_drift.shape_refusals(shape, {"nope": 1}) == [
        "$.nope: no member of ConverseResponse"
    ]


def test_every_known_finding_says_why() -> None:
    entries = spec_drift.read_known()
    assert entries
    for entry in entries:
        assert set(entry) == {"vendor", "kind", "operation", "name", "reason"}
        assert entry["vendor"] in spec_drift.VENDORS
        assert entry["reason"].strip()
