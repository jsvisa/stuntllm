"""The Gemini `generateContent` request, as the API reference defines it.

The anchor is the `GenerateContentRequest` of Google's Generative Language API. Gemini's
JSON is proto3 JSON: the parser takes either spelling of a field it knows — `top_k` and
`topK` are the same field — and refuses a name it does not know with `Invalid JSON payload
received. Unknown name "x": Cannot find field`, a 400 `INVALID_ARGUMENT`. So this schema
accepts both spellings of every known field and refuses every other name, which is
exactly the net a gateway inventing a field falls through.
"""

from __future__ import annotations

import re

from stuntllm.specs import (
    Node,
    anything,
    array,
    boolean,
    integer,
    mapping,
    number,
    string,
)

UNKNOWN = 'Invalid JSON payload received. Unknown name "{name}": Cannot find field'
MISSING = 'Invalid JSON payload received. Missing required field "{name}".'
"""Proto3 JSON's wordings: the parser names the name it could not bind."""


def _both(camel: str) -> dict[str, str]:
    """The alias map that lets a field travel under its proto name too: `topK` and `top_k`."""
    snake = re.sub(r"([A-Z])", lambda letter: "_" + letter.group(1).lower(), camel)
    return {snake: camel} if snake != camel else {}


def _fields(**camel: Node) -> tuple[dict[str, Node], dict[str, str]]:
    """The fields of a proto message under their JSON names, each answering its proto name."""
    aliases: dict[str, str] = {}
    for name in camel:
        aliases.update(_both(name))
    return dict(camel), aliases


def _message(
    fields: dict[str, Node],
    aliases: dict[str, str],
    required: tuple[str, ...] = (),
) -> Node:
    """A proto message: the fields, both spellings, the parser's words for a stranger."""
    return mapping(fields, required=required, aliases=aliases, unknown=UNKNOWN, missing=MISSING)


def _part() -> Node:
    """A `Part`: one piece of a `Content`, told apart by which field is set."""
    fields, aliases = _fields(
        text=string(),
        inlineData=mapping({"mimeType": string(), "data": string()}),
        functionCall=mapping({"name": string(), "args": anything()}),
        functionResponse=mapping({"name": string(), "response": anything()}),
        fileData=mapping({"fileUri": string(), "mimeType": string()}),
        executableCode=mapping({"language": string(), "code": string()}),
        codeExecutionResult=mapping({"outcome": string(), "output": string()}),
        thought=boolean(),
    )
    return _message(fields, aliases)


def _content() -> Node:
    """A `Content`: a speaker and the parts it said. The role is a plain proto string —
    the parser binds any name, `tool` and `function` included — not an enum to police."""
    fields, aliases = _fields(role=string(), parts=array(_part()))
    return _message(fields, aliases)


def _thinking_config() -> Node:
    """`thinkingConfig`: how much a thinking model may think, and whether to show it."""
    fields, aliases = _fields(
        thinkingBudget=integer(minimum=-1),
        includeThoughts=boolean(),
    )
    return _message(fields, aliases)


def _generation_config() -> Node:
    """`generationConfig`: how the answer is sampled and shaped."""
    fields, aliases = _fields(
        temperature=number(minimum=0, maximum=2),
        topP=number(minimum=0, maximum=1),
        topK=integer(),
        candidateCount=integer(minimum=1),
        maxOutputTokens=integer(),
        stopSequences=array(string()),
        responseMimeType=string(),
        responseSchema=anything(),
        seed=integer(),
        responseLogprobs=boolean(),
        logprobs=integer(),
        presencePenalty=number(minimum=-2, maximum=2),
        frequencyPenalty=number(minimum=-2, maximum=2),
        thinkingConfig=_thinking_config(),
    )
    return _message(fields, aliases)


def _safety_setting() -> Node:
    """One `safetySettings` entry: what to judge, and how hard to block it."""
    fields, aliases = _fields(
        category=string(
            enum=(
                "HARM_CATEGORY_UNSPECIFIED",
                "HARM_CATEGORY_HARASSMENT",
                "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
                "HARM_CATEGORY_CIVIC_INTEGRITY",
            )
        ),
        threshold=string(
            enum=(
                "BLOCK_NONE",
                "BLOCK_ONLY_HIGH",
                "BLOCK_MEDIUM_AND_ABOVE",
                "BLOCK_LOW_AND_ABOVE",
                "BLOCK_UNSPECIFIED",
                "OFF",
            )
        ),
        method=string(enum=("SEVERITY", "PROBABILITY", "METHOD_UNSPECIFIED")),
    )
    return _message(fields, aliases, required=("category", "threshold"))


def _tool() -> Node:
    """A `Tool`: what the model may call. A function declaration takes a name at least."""
    fields, aliases = _fields(
        functionDeclarations=array(
            mapping(
                {
                    "name": string(),
                    "description": string(),
                    "parameters": anything(),
                    "parametersJsonSchema": anything(),
                },
                required=("name",),
                unknown=UNKNOWN,
                missing=MISSING,
            )
        ),
        googleSearch=mapping({}),
        codeExecution=mapping({}),
    )
    return _message(fields, aliases)


def _tool_config() -> Node:
    """`toolConfig`: which of the tools a call may pick."""
    fields, aliases = _fields(
        functionCallingConfig=mapping(
            {
                "mode": string(enum=("MODE_UNSPECIFIED", "AUTO", "ANY", "NONE")),
                "allowedFunctionNames": array(string()),
            },
            unknown=UNKNOWN,
            missing=MISSING,
        )
    )
    return _message(fields, aliases)


REQUEST: Node = _message(
    {
        "contents": array(_content()),
        "generationConfig": _generation_config(),
        "safetySettings": array(_safety_setting()),
        "systemInstruction": _content(),
        "tools": array(_tool()),
        "toolConfig": _tool_config(),
        "cachedContent": string(),
        "labels": mapping({}, additional=string()),
    },
    {},
    required=("contents",),
)
"""The `GenerateContentRequest`, whole. One field is required: what the conversation is."""


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request Gemini takes."""
    return REQUEST.check(body)
