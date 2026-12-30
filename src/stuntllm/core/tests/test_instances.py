"""The minimal instance of a schema: valid by a real JSON Schema validator, the same every
time, and none at all where it cannot be vouched for."""

from __future__ import annotations

import json
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from stuntllm.core.instances import NoInstance, instance_of


def obj(*required: str, **properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


NODE = obj(
    "value",
    "next",
    "children",
    value={"type": "integer"},
    next={"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]},
    children={"type": "array", "items": {"$ref": "#/$defs/node"}},
)

BUILT: list[tuple[str, Any, Any]] = [
    ("true", True, None),
    ("anything", {}, None),
    ("null", {"type": "null"}, None),
    ("boolean", {"type": "boolean"}, False),
    ("integer", {"type": "integer"}, 0),
    ("number", {"type": "number"}, 0),
    ("string", {"type": "string"}, ""),
    ("array", {"type": "array", "items": {"type": "string"}}, []),
    ("object", {"type": "object"}, {}),
    ("first type", {"type": ["string", "null"]}, ""),
    (
        "unbuildable first type",
        {"type": ["integer", "null"], "minimum": 2, "maximum": 1},
        None,
    ),
    ("required only", obj("a", a={"type": "string"}, b={"type": "string"}), {"a": ""}),
    ("required undeclared", {"type": "object", "required": ["x"]}, {"x": None}),
    (
        "required by additionalProperties",
        {"type": "object", "required": ["x"], "additionalProperties": {"type": "integer"}},
        {"x": 0},
    ),
    ("const", {"const": {"a": [1]}}, {"a": [1]}),
    ("enum", {"enum": ["b", "a"]}, "b"),
    ("enum of the type", {"type": "integer", "enum": ["b", True, 3]}, 3),
    ("default", {"type": "integer", "default": 7}, 7),
    ("default not taken", {"type": "integer", "default": "x"}, 0),
    ("anyOf", {"anyOf": [{"type": "string"}, {"type": "integer"}]}, ""),
    ("anyOf past false", {"anyOf": [False, {"type": "integer"}]}, 0),
    ("oneOf", {"oneOf": [{"type": "integer"}, {"type": "number"}, {"type": "null"}]}, None),
    (
        "anyOf beside properties",
        {**obj("a", a={"type": "string"}), "anyOf": [{"required": ["b"]}]},
        {"a": "", "b": None},
    ),
    (
        "allOf",
        {"allOf": [obj("a", a={"type": "string"}), obj("b", b={"type": "integer"})]},
        {"a": "", "b": 0},
    ),
    (
        "allOf of bounds",
        {"allOf": [{"type": "integer", "minimum": 2}, {"type": "number", "minimum": 5}]},
        5,
    ),
    ("$ref", {"$ref": "#/$defs/a", "$defs": {"a": {"type": "integer"}}}, 0),
    ("definitions", {"$ref": "#/definitions/a", "definitions": {"a": {"type": "null"}}}, None),
    (
        "recursive",
        {"$ref": "#/$defs/node", "$defs": {"node": NODE}},
        {"value": 0, "next": None, "children": []},
    ),
    (
        "recursive root",
        obj("child", child={"anyOf": [{"$ref": "#"}, {"type": "null"}]}),
        {"child": {"child": None}},
    ),
    (
        "items",
        {"type": "array", "items": {"type": "string"}, "minItems": 2},
        ["", ""],
    ),
    (
        "prefixItems",
        {"type": "array", "prefixItems": [{"type": "integer"}], "minItems": 2},
        [0, None],
    ),
    ("minLength", {"type": "string", "minLength": 3}, "aaa"),
    ("minimum", {"type": "integer", "minimum": 3}, 3),
    ("fractional minimum", {"type": "integer", "minimum": 2.5}, 3),
    ("negative maximum", {"type": "integer", "maximum": -4}, -4),
    ("exclusive minimum", {"type": "integer", "exclusiveMinimum": 0}, 1),
    ("exclusive maximum", {"type": "number", "exclusiveMaximum": 0}, -1),
    ("narrow range", {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}, 0.5),
    ("multipleOf", {"type": "integer", "minimum": 7, "multipleOf": 5}, 10),
    ("float multipleOf", {"type": "number", "minimum": 0.25, "multipleOf": 0.1}, None),
    ("integer of a half", {"type": "integer", "minimum": 1, "multipleOf": 0.5}, 1),
    ("inferred object", {"properties": {"a": {}}, "required": ["a"]}, {"a": None}),
    ("inferred array", {"items": {}, "minItems": 1}, [None]),
]


@pytest.mark.parametrize(
    ("schema", "expected"),
    [(schema, expected) for _, schema, expected in BUILT],
    ids=[name for name, _, _ in BUILT],
)
def test_an_instance_is_minimal_valid_and_the_same_every_time(schema: Any, expected: Any) -> None:
    value = instance_of(schema)
    Draft202012Validator(schema).validate(value)
    assert instance_of(schema) == value
    if expected is not None or schema in (True, {}):
        assert value == expected


@pytest.mark.parametrize(
    "written",
    ["date-time", "date", "time", "duration", "email", "hostname", "uri", "uuid", "ipv4", "ipv6"],
)
def test_a_format_has_a_value_its_validator_takes(written: str) -> None:
    schema = {"type": "string", "format": written}
    checker = Draft202012Validator.FORMAT_CHECKER
    Draft202012Validator(schema, format_checker=checker).validate(instance_of(schema))
    assert instance_of(schema)


def deep(levels: int) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "integer"}
    for _ in range(levels):
        schema = obj("a", a=schema)
    return schema


def nested(levels: int) -> list[Any]:
    value: list[Any] = []
    for _ in range(levels):
        value = [value]
    return value


DOUBLING = {"anyOf": [{"$ref": "#/$defs/a"}, {"$ref": "#/$defs/a"}]}

REFUSED: list[tuple[str, Any]] = [
    ("false", False),
    ("not a schema", "string"),
    ("a list", [1]),
    ("nothing", None),
    ("unknown type", {"type": "banana"}),
    ("a type that is no text", {"type": 3}),
    ("empty enum", {"enum": []}),
    ("empty anyOf", {"anyOf": []}),
    ("both branches of oneOf", {"oneOf": [{"type": "integer"}, {"type": "number"}]}),
    ("pattern", {"type": "string", "pattern": "^a+$"}),
    ("not", {"type": "integer", "not": {"const": 0}}),
    ("if", {"type": "integer", "if": {"const": 0}, "then": False}),
    ("contains", {"type": "array", "contains": {"type": "string"}}),
    ("minProperties", {"type": "object", "minProperties": 1}),
    ("unique items", {"type": "array", "minItems": 2, "uniqueItems": True, "items": True}),
    ("required and forbidden", {**obj("a"), "additionalProperties": False}),
    ("required false", obj("a", a=False)),
    ("empty range", {"type": "integer", "minimum": 2, "maximum": 1}),
    ("no multiple in range", {"type": "integer", "minimum": 1, "maximum": 4, "multipleOf": 5}),
    ("lengths that cross", {"type": "string", "minLength": 3, "maxLength": 1}),
    ("format too long", {"type": "string", "format": "uuid", "maxLength": 4}),
    ("unresolvable", {"$ref": "#/$defs/absent"}),
    ("remote", {"$ref": "https://example.com/s.json"}),
    ("anchor", {"$ref": "#thing"}),
    ("ref to itself", {"$ref": "#"}),
    ("ref that is no text", {"$ref": 5}),
    ("required recursion", obj("a", a={"$ref": "#"})),
    ("too deep", deep(100)),
    ("far too deep", deep(5000)),
    ("deep default", {"default": nested(500)}),
    ("huge minItems", {"type": "array", "minItems": 10**9}),
    ("huge minLength", {"type": "string", "minLength": 10**12}),
    (
        "large by multiplication",
        {
            "type": "array",
            "minItems": 100,
            "items": {"type": "array", "minItems": 100, "items": {"type": "string"}},
        },
    ),
    ("exponential", {"$ref": "#/$defs/a", "$defs": {"a": {"allOf": [DOUBLING, DOUBLING]}}}),
    ("an endless number", {"type": "number", "minimum": float("inf")}),
    ("a number that is none", {"const": float("nan")}),
    ("a lone surrogate", {"const": "\ud800"}),
    ("a huge number", {"type": "number", "minimum": 10**400, "multipleOf": 0.5}),
]


@pytest.mark.parametrize(
    "schema", [schema for _, schema in REFUSED], ids=[name for name, _ in REFUSED]
)
def test_what_cannot_be_vouched_for_has_no_instance(schema: Any) -> None:
    with pytest.raises(NoInstance):
        instance_of(schema)


def test_an_instance_is_json() -> None:
    assert json.dumps(instance_of({"$ref": "#/$defs/node", "$defs": {"node": NODE}}))


@pytest.mark.parametrize(
    "tag",
    [
        # Each is a single value, and so a tag, that no value of its type can be.
        {"const": 1, "type": "string"},
        {"enum": [1], "type": "string"},
    ],
    ids=["const", "enum"],
)
def test_a_branch_whose_tag_cannot_be_filled_is_tried_without_it(tag: dict[str, Any]) -> None:
    branch = {"type": "object", "properties": {"kind": tag}}
    assert instance_of({"anyOf": [branch]}) == {}


def test_the_property_a_discriminator_names_is_filled_as_a_tag() -> None:
    # No single value marks it, so only the discriminator says it is the tag.
    schema = {
        "oneOf": [{"type": "object", "properties": {"kind": {"type": "string"}}}],
        "discriminator": {"propertyName": "kind"},
    }
    assert instance_of(schema) == {"kind": ""}
