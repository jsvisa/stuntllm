"""What a hostile schema costs, and what the mock does not vouch for."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from stuntllm.core import instances
from stuntllm.core.instances import NoInstance, instance_of


def obj(*required: str, **properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


def lists(offset: int) -> dict[str, Any]:
    return {"enum": [[0] * 300 + [at + offset] for at in range(100)]}


def wide(count: int) -> dict[str, Any]:
    return {"type": "object", "properties": {f"p{at}": True for at in range(count)}}


REF = {"$ref": "#/$defs/a"}

COSTLY: dict[str, Any] = {
    "deep enums merged per branch": {**lists(0), "anyOf": [REF] * 60, "$defs": {"a": lists(1000)}},
    "a long $ref resolved per branch": {
        "anyOf": [REF] * 5000,
        "$defs": {"a": {"$ref": "#" + "/" * 100_000}},
    },
    "wide properties merged per branch": {
        **wide(20_000),
        "anyOf": [REF] * 1000,
        "$defs": {"a": {**wide(20_000), "required": ["zz"], "additionalProperties": False}},
    },
    "a huge required list": {"type": "object", "required": [f"k{at}" for at in range(200_000)]},
    "a huge type list": {"type": ["banana"] * 500_000},
    "a huge allOf": {"allOf": [{}] * 500_000},
    "a huge anyOf of nothing": {"anyOf": [False] * 500_000},
    "a huge enum": {"type": "integer", "enum": ["x"] * 500_000},
    "a huge default": {"default": [0] * 500_000},
    "a huge const": {"const": {f"k{at}": at for at in range(200_000)}},
    "unique items compared": {
        "type": "array",
        "uniqueItems": True,
        "default": [[0] * 100 + [at] for at in range(3000)],
    },
    "huge bounds": {"type": "integer", "enum": list(range(20_000)), "minimum": 10**4000},
}


@pytest.mark.parametrize("name", COSTLY)
def test_a_costly_schema_is_given_up_within_the_budget(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    compared = 0
    resolved = 0
    equal, resolve = instances._equal, instances._resolve

    def counted_equal(*args: Any) -> Any:
        nonlocal compared
        compared += 1
        return equal(*args)

    def counted_resolve(*args: Any) -> Any:
        nonlocal resolved
        resolved += len(args[1])
        return resolve(*args)

    monkeypatch.setattr(instances, "_equal", counted_equal)
    monkeypatch.setattr(instances, "_resolve", counted_resolve)
    # As it is read from a request's body.
    schema = json.loads(json.dumps(COSTLY[name]))
    started = time.perf_counter()
    with pytest.raises(NoInstance):
        instance_of(schema)
    # The counts are the test; the clock only guards against work nobody counted.
    assert time.perf_counter() - started < 1.0
    assert compared <= instances.STEPS
    assert resolved <= 16 * instances.STEPS


NAMED = obj("name", name={"type": "string"})
SHARED: dict[str, Any] = {
    "one $ref twice in allOf": (
        {"allOf": [REF, REF], "$defs": {"a": {"type": "integer"}}},
        0,
    ),
    "a diamond": (
        {
            "allOf": [{"$ref": "#/$defs/b"}, {"$ref": "#/$defs/c"}],
            "$defs": {"a": NAMED, "b": {"allOf": [REF]}, "c": {"allOf": [REF]}},
        },
        {"name": ""},
    ),
    "a base shared with a property": (
        {
            "allOf": [{"$ref": "#/$defs/named"}, obj("owner", owner={"$ref": "#/$defs/owner"})],
            "$defs": {
                "named": NAMED,
                "owner": {"allOf": [{"$ref": "#/$defs/named"}, obj("age", age={})]},
            },
        },
        {"name": "", "owner": {"name": "", "age": None}},
    ),
    "a base as its own property's type": (
        {
            "allOf": [REF, obj("child", child=REF)],
            "$defs": {"a": NAMED},
        },
        {"name": "", "child": {"name": ""}},
    ),
    "recursion through allOf": (
        {
            "$ref": "#/$defs/a",
            "$defs": {
                "a": {"allOf": [NAMED, obj("next", next={"anyOf": [REF, {"type": "null"}]})]}
            },
        },
        {"name": "", "next": None},
    ),
}


@pytest.mark.parametrize("name", SHARED)
def test_a_shared_schema_is_not_recursion(name: str) -> None:
    schema, expected = SHARED[name]
    value = instance_of(schema)
    Draft202012Validator(schema).validate(value)
    assert value == expected


STRING = {"type": "string"}
PATTERN = {"type": "string", "pattern": "^a*$"}

UNVOUCHED: dict[str, Any] = {
    "oneOf beside a pattern": {"oneOf": [STRING, PATTERN]},
    "oneOf beside a not": {"oneOf": [{"type": "integer"}, {"type": "number", "not": {"const": 5}}]},
    "oneOf beside contains": {
        "oneOf": [{"type": "array"}, {"type": "array", "contains": {}, "minContains": 0}]
    },
    "oneOf beside an anchor": {
        "oneOf": [{"type": "integer"}, {"$ref": "#x"}],
        "$defs": {"a": {"$anchor": "x", "type": "integer"}},
    },
    "oneOf beside dependentRequired": {
        "type": "object",
        "required": ["a"],
        "oneOf": [{}, {"dependentRequired": {"a": ["b"]}}],
    },
    "oneOf beside a format": {"oneOf": [STRING, {"type": "string", "format": "email"}]},
    "oneOf beside a nested unknown": {
        "oneOf": [STRING, {"anyOf": [{"allOf": [PATTERN]}]}],
    },
    "oneOf beside a malformed keyword": {"oneOf": [STRING, {"maxLength": "0"}]},
    "a $ref under a nested $id": {
        "$ref": "#/$defs/x",
        "$defs": {
            "x": {"$id": "http://example.com/x", "$defs": {"q": STRING}, "$ref": "#/$defs/q"},
            "q": {"type": "integer"},
        },
    },
    "a $ref through a nested $id": {
        "$ref": "#/$defs/x/$defs/y",
        "$defs": {
            "x": {"$id": "http://example.com/x", "$defs": {"y": {"$ref": "#/$defs/q"}}},
            "q": {"type": "integer"},
        },
    },
    "an enum of the wrong format": {"enum": ["x"], "format": "date"},
    # `additionalProperties` does not apply to a name that a pattern matches.
    "oneOf beside patternProperties": {
        "type": "object",
        "required": ["a"],
        "oneOf": [{}, {"patternProperties": {"a": {}}, "additionalProperties": False}],
    },
    # The `$ref` under the `$id` points into that schema and not into the root's.
    "oneOf beside a $ref under a nested $id": {
        "oneOf": [
            STRING,
            {"$id": "http://example.com/x", "$ref": "#/$defs/q", "$defs": {"q": STRING}},
        ],
        "$defs": {"q": {"type": "integer"}},
    },
}


@pytest.mark.parametrize("name", UNVOUCHED)
def test_what_cannot_be_judged_is_not_vouched_for(name: str) -> None:
    with pytest.raises(NoInstance):
        instance_of(UNVOUCHED[name])


EXACT: dict[str, Any] = {
    "exclusiveMinimum 1e300": {"type": "number", "exclusiveMinimum": 1e300},
    "exclusiveMaximum -1e300": {"type": "number", "exclusiveMaximum": -1e300},
    "exclusiveMinimum 1e16": {"type": "number", "exclusiveMinimum": 1e16},
    "integer over 1e300": {"type": "integer", "minimum": 1e300},
    "a percent-encoded $ref": {"$ref": "#/$defs/a%20b", "$defs": {"a b": {"type": "integer"}}},
    "a root $id": {"$id": "http://example.com/x", **REF, "$defs": {"a": {"type": "null"}}},
    "a default of the wrong format": {"type": "string", "format": "date-time", "default": "x"},
    "an enum past a wrong format": {"enum": ["x", "2000-01-02"], "format": "date"},
    "a const of its format": {"const": "a@b.example", "format": "email"},
}


@pytest.mark.parametrize("name", EXACT)
def test_an_instance_holds_by_the_exact_values(name: str) -> None:
    schema = EXACT[name]
    checker = Draft202012Validator.FORMAT_CHECKER
    Draft202012Validator(schema, format_checker=checker).validate(instance_of(schema))
