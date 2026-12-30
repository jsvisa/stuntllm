"""Reading a `generateContent` request, and the requests of its sibling methods.

A model's path ends in its name and the method called on it
(`models/gemini-2.5-flash:generateContent`), so the last segment of the path says both.

A body marker may sit in the last turn on the user's side, or else in the request's `labels`.
In Gemini a turn's role may be left out, and a tool's result comes back as a turn of its own
role, so a turn is the user's when its role is `user`, names a tool, or is missing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from stuntllm.core import jsonio
from stuntllm.core.directives import strings_of
from stuntllm.core.plan import (
    CacheStyle,
    PromptPart,
    ReasoningRequest,
    RequestDescription,
    Shape,
    forced_call,
    shape_reader,
)

GENERATE = "generateContent"
STREAM = "streamGenerateContent"
COUNT_TOKENS = "countTokens"
EMBED = "embedContent"
BATCH_EMBED = "batchEmbedContents"
PREDICT = "predict"

METHODS: Final[tuple[str, ...]] = (
    GENERATE,
    STREAM,
    COUNT_TOKENS,
    EMBED,
    BATCH_EMBED,
    PREDICT,
)
"""The methods a model's name can end with, and so the ones the mock serves."""

TOOL_ROLES: Final[tuple[str, ...]] = ("function", "tool")
"""The roles a tool's result may come back as; a missing role is the user's."""


@dataclass(frozen=True)
class Target:
    """What the last segment of a model's path names: the model, and the method called on it."""

    model: str
    method: str


def target_of(segment: str) -> Target | None:
    """The model and the method that `segment` names; None when it names no method the mock
    serves."""
    model, separator, method = segment.rpartition(":")
    if not separator or not model or method not in METHODS:
        return None
    return Target(model=model, method=method)


class GenerateContentRequest(RequestDescription):
    """A `generateContent` request, with what its answer depends on."""

    as_array: bool = False
    """`streamGenerateContent` without `alt=sse`: the stream is a JSON array, not events."""


def _either(value: object, name: str, written: str) -> Any:
    """A field by its REST name or the proto's snake case, which some clients write."""
    if not isinstance(value, Mapping):
        return None
    return value.get(name, value.get(written))


SCHEMA_DEPTH: Final = 64
"""How deeply a `Schema` is read; past it the schema takes nothing, and nothing is shaped."""

_SCHEMAS: Final = ("items", "additionalProperties")
_SCHEMA_LISTS: Final = ("anyOf", "prefixItems")
_SCHEMA_MAPS: Final = ("properties", "$defs")
_RENAMED: Final = {
    "any_of": "anyOf",
    "additional_properties": "additionalProperties",
    "max_items": "maxItems",
    "max_length": "maxLength",
    "max_properties": "maxProperties",
    "min_items": "minItems",
    "min_length": "minLength",
    "min_properties": "minProperties",
    "defs": "$defs",
    "ref": "$ref",
}
_COUNTS: Final = (
    "maxItems",
    "maxLength",
    "maxProperties",
    "minItems",
    "minLength",
    "minProperties",
)


def _int64(written: str) -> bool:
    """Whether a string is a count an int64 holds. `isdigit` alone takes `²`, which `int`
    refuses, and digits of other scripts."""
    return len(written) < 19 and written.isascii() and written.isdecimal()


def json_schema_of(schema: object, depth: int = 0) -> Any:
    """Gemini's `Schema` as JSON Schema: `Type` is written in upper case, `nullable` stands
    for a null branch, a reference is `ref` into `defs`, and an int64 count is a string
    (`Schema` in the `google-genai` SDK's types)."""
    if not isinstance(schema, Mapping):
        return schema
    if depth > SCHEMA_DEPTH:
        return False
    read: dict[str, Any] = {}
    for written, value in schema.items():
        key = _RENAMED.get(str(written), str(written))
        if key == "type" and isinstance(value, str):
            if value.upper() != "TYPE_UNSPECIFIED":
                read[key] = value.lower()
            continue
        if key in _SCHEMAS:
            value = json_schema_of(value, depth + 1)
        elif key in _SCHEMA_LISTS and isinstance(value, list):
            value = [json_schema_of(one, depth + 1) for one in value]
        elif key in _SCHEMA_MAPS and isinstance(value, Mapping):
            value = {name: json_schema_of(one, depth + 1) for name, one in value.items()}
        elif key in _COUNTS and isinstance(value, str) and _int64(value):
            value = int(value)
        elif key == "$ref" and isinstance(value, str):
            value = value.replace("#/defs/", "#/$defs/")
        read[key] = value
    if read.pop("nullable", None) is True:
        defs = {"$defs": read.pop("$defs")} if "$defs" in read else {}
        return {**defs, "anyOf": [read, {"type": "null"}]}
    return read


@shape_reader
def shape_of(body: Mapping[str, Any]) -> Shape | None:
    """What a `generateContent` request forces: a function calling mode of `ANY`, which wins,
    or the JSON mime type, with the schema of `responseSchema` or `responseJsonSchema`."""
    config = _either(body.get("toolConfig"), "functionCallingConfig", "function_calling_config")
    if _either(config, "mode", "mode") == "ANY":
        given = body.get("tools")
        tools: list[tuple[object, object]] = []
        for tool in given if isinstance(given, list) else []:
            declared = _either(tool, "functionDeclarations", "function_declarations")
            for one in declared if isinstance(declared, list) else []:
                if not isinstance(one, Mapping):
                    continue
                schema = _either(one, "parametersJsonSchema", "parameters_json_schema")
                if schema is None:
                    schema = json_schema_of(one.get("parameters"))
                tools.append((one.get("name"), schema))
        allowed = _either(config, "allowedFunctionNames", "allowed_function_names")
        return forced_call(tools, allowed if isinstance(allowed, list) and allowed else None)
    generation = body.get("generationConfig")
    if _either(generation, "responseMimeType", "response_mime_type") != "application/json":
        return None
    schema = _either(generation, "responseJsonSchema", "response_json_schema")
    if schema is None:
        schema = _either(generation, "_responseJsonSchema", "_response_json_schema")
    if schema is None:
        schema = json_schema_of(_either(generation, "responseSchema", "response_schema"))
    return Shape(json_schema=schema)


def generate_description(
    protocol: str,
    operation: str,
    model: str,
    body: Mapping[str, Any],
    *,
    stream: bool = False,
    as_array: bool = False,
) -> GenerateContentRequest:
    """The common description of a `generateContent` request.

    Thought parts are answered only when the request asked to include them. The prompt is what
    the implicit cache reads: the system instruction, the tools, then the conversation.
    """
    return GenerateContentRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        stream=stream,
        as_array=as_array,
        reasoning=ReasoningRequest(enabled=include_thoughts(body)),
        prompt=prompt_of(body),
        cache_style=CacheStyle.PREFIX,
        shape=shape_of(body),
        body_markers=markers(last_turn(contents_of(body)), body.get("labels")),
    )


def count_description(
    protocol: str, operation: str, model: str, body: Mapping[str, Any]
) -> RequestDescription:
    """The common description of a `countTokens` request.

    It counts the same prompt a `generateContent` request would, so `cache: "auto"` counts it
    the same way and the two agree.
    """
    return RequestDescription(
        protocol=protocol,
        operation=operation,
        model=model,
        prompt=prompt_of(body),
        cache_style=CacheStyle.PREFIX,
        body_markers=markers(last_turn(contents_of(body)), body.get("labels")),
    )


def prompt_of(body: Mapping[str, Any]) -> tuple[PromptPart, ...]:
    """The prompt as the implicit cache reads it: one prefix, system instruction first."""
    return (
        PromptPart(
            text=jsonio.canonical(
                [body.get("systemInstruction"), body.get("tools"), contents_of(body)]
            )
        ),
    )


def contents_of(body: Mapping[str, Any]) -> Any:
    """The conversation. One content with no list around it is a conversation of one."""
    contents = body.get("contents", [])
    return [contents] if isinstance(contents, Mapping) else contents


THOUGHT_SWITCHES: Final[tuple[str, ...]] = ("includeThoughts", "include_thoughts")
"""How a request says it wants the thoughts in the answer: the REST field's name, and the one
the official SDK writes, which is the same in snake case."""


def include_thoughts(body: Mapping[str, Any]) -> bool:
    """Whether the request asked for the model's thoughts to be in the answer."""
    config = body.get("generationConfig")
    thinking = config.get("thinkingConfig") if isinstance(config, Mapping) else None
    if not isinstance(thinking, Mapping):
        return False
    return any(thinking.get(name) is True for name in THOUGHT_SWITCHES)


def last_turn(contents: object) -> object | None:
    """Where a body marker may sit: the last turn on the user's side of `contents`."""
    if isinstance(contents, str):
        contents = [contents]
    if not isinstance(contents, list):
        return None
    for turn in reversed(contents):
        if isinstance(turn, str):
            return turn
        if not isinstance(turn, Mapping):
            continue
        role = turn.get("role")
        if role in TOOL_ROLES or role == "user" or not role:
            return turn
    return None


def markers(*places: object) -> tuple[Any, ...]:
    """The places of a body a marker may sit in, most specific first; each holds a string."""
    return tuple(place for place in places if any(strings_of(place)))
