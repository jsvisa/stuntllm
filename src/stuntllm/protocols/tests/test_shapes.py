"""Reading the shape a request forces cannot fail, whatever JSON the request holds."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from typing import Any

import pytest

from stuntllm.protocols.anthropic_compat.request import shape_of as messages_shape
from stuntllm.protocols.bedrock_runtime.converse import shape_of as converse_shape
from stuntllm.protocols.gemini_compat.request import shape_of as gemini_shape
from stuntllm.protocols.openai_compat.request import chat_shape, responses_shape

KEYS = [
    "tool_choice tools type function name parameters allowed_tools mode response_format",
    "json_schema schema text format input_schema output_config output_format toolConfig",
    "toolChoice any tool toolSpec inputSchema json outputConfig textFormat structure",
    "jsonSchema functionCallingConfig function_calling_config allowedFunctionNames",
    "functionDeclarations parametersJsonSchema generationConfig responseMimeType",
    "responseSchema responseJsonSchema properties items anyOf nullable ref defs required",
    "minItems maxItems minLength maxLength minProperties maxProperties enum",
]
NAMES = [name for line in KEYS for name in line.split()]
WORDS = [
    "required",
    "function",
    "allowed_tools",
    "json_schema",
    "json_object",
    "any",
    "tool",
    "ANY",
    "OBJECT",
    "STRING",
]
SCALARS: list[Any] = [
    None,
    True,
    0,
    -1,
    1.5,
    10**400,
    "",
    "²",
    "\u0661",
    "9" * 5000,
    "application/json",
    "[" * 100_000,
    "1" * 5000,
    *WORDS,
]


def anything(chance: random.Random, depth: int) -> Any:
    if depth <= 0 or chance.random() < 0.3:
        return chance.choice(SCALARS)
    if chance.random() < 0.3:
        return [anything(chance, depth - 1) for _ in range(chance.randrange(3))]
    return {chance.choice(NAMES): anything(chance, depth - 1) for _ in range(chance.randrange(6))}


FORCING: list[dict[str, Any]] = [
    {"tool_choice": "required"},
    {"tool_choice": {"type": "any"}},
    {"toolConfig": {"toolChoice": {"any": {}}, "functionCallingConfig": {"mode": "ANY"}}},
    {"generationConfig": {"responseMimeType": "application/json"}},
    {},
]

READERS: dict[str, Callable[[dict[str, Any]], object]] = {
    "chat": chat_shape,
    "responses": responses_shape,
    "messages": messages_shape,
    "converse": converse_shape,
    "gemini": gemini_shape,
}


@pytest.mark.parametrize("name", READERS)
def test_no_json_makes_a_reader_raise(name: str) -> None:
    # The reader itself, without the guard that keeps a fault of it from the request.
    read = getattr(READERS[name], "__wrapped__", READERS[name])
    chance = random.Random(name)
    for _ in range(4000):
        body = anything(chance, 6)
        if not isinstance(body, dict):
            body = {chance.choice(NAMES): body}
        for forcing in FORCING:
            read({**body, **forcing})
        # The random value as a schema of Gemini's.
        schema = {"type": "OBJECT", "minItems": chance.choice(SCALARS), "properties": body}
        read(
            {"generationConfig": {"responseMimeType": "application/json", "responseSchema": schema}}
        )


@pytest.mark.parametrize("count", ["²", "9" * 5000, "\u0661"])
def test_a_gemini_count_that_is_no_number_is_left_as_written(count: str) -> None:
    body = {
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {"type": "STRING", "maxLength": count},
        }
    }
    shape = gemini_shape(json.loads(json.dumps(body)))
    assert shape is not None
    assert shape.json_schema == {"type": "string", "maxLength": count}


def test_a_gemini_count_written_as_a_string_is_a_number() -> None:
    body = {
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {"type": "ARRAY", "minItems": "2", "items": {"type": "STRING"}},
        }
    }
    shape = gemini_shape(body)
    assert shape is not None
    assert shape.json_schema["minItems"] == 2
