"""The `generateContent` request of the Gemini API and of Vertex AI.

The anchors are the `GenerateContentRequest` of each API: Google's protos, which
`tools/spec_drift.py` compares this with, and the Gemini API's reference, which is ahead of
its proto. There is a tree for each API. Vertex AI's takes every field of the Gemini API's too:
that Vertex AI refuses any of them is not verified, and the official SDK sends several. Gemini's
JSON is proto3 JSON: the parser takes either spelling of a field it knows — `top_k` and
`topK` are the same field — and refuses a name it does not know with `Invalid JSON payload
received. Unknown name "x": Cannot find field`, a 400 `INVALID_ARGUMENT`. So this schema
accepts both spellings of every known field and refuses every other name, which is
exactly the net a gateway inventing a field falls through. A `null` is an unset field to
the parser, wherever it stands.

The trees are strict about the request, its contents and parts, the generation and safety
settings and the tools' own names; what a tool or a media setting is configured with takes
any value.
"""

from __future__ import annotations

import re
from dataclasses import replace

from stuntllm.specs import (
    Node,
    anything,
    array,
    boolean,
    integer,
    mapping,
    number,
    quoted,
    string,
)

UNKNOWN = 'Invalid JSON payload received. Unknown name "{name}": Cannot find field'
MISSING = 'Invalid JSON payload received. Missing required field "{name}".'
"""Proto3 JSON's wordings: the parser names the name it could not bind."""


def _number(*, minimum: float | None = None, maximum: float | None = None) -> Node:
    """A proto float or double: proto3 JSON takes it in a string too."""
    return quoted(number(minimum=minimum, maximum=maximum))


def _integer(*, minimum: float | None = None) -> Node:
    """A proto int: `40`, `40.0` and `"40"`."""
    return quoted(integer(minimum=minimum))


def _list(items: Node) -> Node:
    """A repeated field. Google's own examples write one `parts` or `contents` object with
    no list around it, so one element is taken for a list of it."""
    return replace(array(items), single=True)


def _enum(*values: str) -> Node:
    """A proto enum: its name, in any case (Google's examples write `"auto"`), or its number.
    With no `values`, the names are not checked."""
    return Node(kinds=(str, int), enum=values, any_case=True)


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


def _of(typed: dict[str, Node], *names: str, required: tuple[str, ...] = ()) -> Node:
    """A message of the typed fields and of fields that take any value (`names`)."""
    fields, aliases = _fields(**{name: anything() for name in names}, **typed)
    return _message(fields, aliases, required)


def _record(*names: str, required: tuple[str, ...] = (), **typed: Node) -> Node:
    """`_of`, the typed fields as keywords."""
    return _of(typed, *names, required=required)


def _part() -> Node:
    """A `Part`: one piece of a `Content`, told apart by which field is set."""
    fields = {
        "text": string(),
        "inlineData": _record(mimeType=string(), data=string(), displayName=string()),
        "functionCall": _record("id", "args", "partialArgs", "willContinue", name=string()),
        "functionResponse": _record(
            "id", "response", "parts", "willContinue", name=string(), scheduling=_enum()
        ),
        "fileData": _record(fileUri=string(), mimeType=string(), displayName=string()),
        "executableCode": _record("id", language=_enum(), code=string()),
        "codeExecutionResult": _record("id", outcome=_enum(), output=string()),
        "thought": boolean(),
        "thoughtSignature": string(),
        "videoMetadata": anything(),
        "mediaResolution": anything(),
    }
    for name in (
        "partMetadata",
        "mediaProcessing",
        "audioTranscription",
        "speechMetadata",
        "imageMetadata",
        "toolCall",
        "toolResponse",
    ):
        fields[name] = anything()
    return _of(fields)


def _content() -> Node:
    """A `Content`: a speaker and the parts it said. The role is a plain proto string —
    the parser binds any name, `tool` and `function` included — not an enum to police."""
    return _record(role=string(), parts=_list(_part()))


def _thinking_config() -> Node:
    """`thinkingConfig`: how much a thinking model may think, and whether to show it."""
    return _record(
        thinkingBudget=_integer(minimum=-1),
        includeThoughts=boolean(),
        thinkingLevel=_enum(),
    )


def _generation_config(vertex: bool) -> Node:
    """`generationConfig`: how the answer is sampled and shaped."""
    either_api = {
        "temperature": _number(minimum=0, maximum=2),
        "topP": _number(minimum=0, maximum=1),
        # An integer to the Gemini API, a float to Vertex AI.
        "topK": _number() if vertex else _integer(),
        "candidateCount": _integer(minimum=1),
        "maxOutputTokens": _integer(),
        "stopSequences": _list(string()),
        "responseMimeType": string(),
        "responseSchema": anything(),
        "responseJsonSchema": anything(),
        "seed": _integer(),
        "responseLogprobs": boolean(),
        "logprobs": _integer(),
        "presencePenalty": _number(minimum=-2, maximum=2),
        "frequencyPenalty": _number(minimum=-2, maximum=2),
        "thinkingConfig": _thinking_config(),
        "responseModalities": _list(_enum()),
        "speechConfig": anything(),
        "imageConfig": anything(),
        "mediaResolution": _enum(),
    }
    own = ["routingConfig", "audioTimestamp", "modelConfig"] if vertex else []
    return _of(
        either_api,
        # The proto spells the JSON schema a second time, with a leading underscore.
        "_responseJsonSchema",
        "enableEnhancedCivicAnswers",
        "enableAffectiveDialog",
        "responseFormat",
        "translationConfig",
        "audioTranscriptionConfig",
        *own,
    )


HARM_CATEGORIES = tuple(
    f"HARM_CATEGORY_{name}"
    for name in (
        "UNSPECIFIED",
        "DEROGATORY",
        "TOXICITY",
        "VIOLENCE",
        "SEXUAL",
        "MEDICAL",
        "DANGEROUS",
        "HARASSMENT",
        "HATE_SPEECH",
        "SEXUALLY_EXPLICIT",
        "DANGEROUS_CONTENT",
        "CIVIC_INTEGRITY",
        "JAILBREAK",
        "IMAGE_HATE",
        "IMAGE_DANGEROUS_CONTENT",
        "IMAGE_HARASSMENT",
        "IMAGE_SEXUALLY_EXPLICIT",
    )
)
"""Both APIs' names together, the Gemini API's older ones with them."""

THRESHOLDS = (
    "BLOCK_NONE",
    "BLOCK_ONLY_HIGH",
    "BLOCK_MEDIUM_AND_ABOVE",
    "BLOCK_LOW_AND_ABOVE",
    "HARM_BLOCK_THRESHOLD_UNSPECIFIED",
    "OFF",
)


def _safety_setting(vertex: bool) -> Node:
    """One `safetySettings` entry: what to judge, and how hard to block it."""
    fields = {
        "category": _enum(*HARM_CATEGORIES),
        "threshold": _enum(*THRESHOLDS),
    }
    if vertex:
        fields["method"] = _enum("SEVERITY", "PROBABILITY", "HARM_BLOCK_METHOD_UNSPECIFIED")
    return _of(fields, required=("category", "threshold"))


def _tool(vertex: bool) -> Node:
    """A `Tool`: what the model may call. A function declaration takes a name at least."""
    declared = ["description", "parameters", "parametersJsonSchema", "response"]
    declared += ["responseJsonSchema", "behavior"]
    declarations = _list(_record(*declared, name=string(), required=("name",)))
    kinds = ["googleSearch", "googleSearchRetrieval", "codeExecution", "urlContext"]
    kinds += ["computerUse", "googleMaps", "fileSearch", "mcpServers"]
    if vertex:
        kinds += ["retrieval", "enterpriseWebSearch", "parallelAiSearch", "exaAiSearch"]
    return _record(*kinds, functionDeclarations=declarations)


def _tool_config(vertex: bool) -> Node:
    """`toolConfig`: which of the tools a call may pick."""
    calling = ["streamFunctionCallArguments"] if vertex else []
    picked = _record(
        *calling,
        mode=_enum("MODE_UNSPECIFIED", "AUTO", "ANY", "NONE", "VALIDATED"),
        allowedFunctionNames=_list(string()),
    )
    return _record(
        "retrievalConfig", "includeServerSideToolInvocations", functionCallingConfig=picked
    )


def _request(vertex: bool) -> Node:
    """The `GenerateContentRequest`, whole. One field is required: what the conversation
    is."""
    either_api = {
        "model": string(),
        "contents": _list(_content()),
        "generationConfig": _generation_config(vertex),
        "safetySettings": _list(_safety_setting(vertex)),
        "systemInstruction": _content(),
        "tools": _list(_tool(vertex)),
        "toolConfig": _tool_config(vertex),
        "cachedContent": string(),
        "labels": mapping({}, additional=string()),
    }
    others = ["serviceTier", "store", "continuationToken", "cacheControl"]
    if vertex:
        others.append("modelArmorConfig")
    return _of(either_api, *others, required=("contents",))


REQUEST: Node = _request(vertex=False)
VERTEX_REQUEST: Node = _request(vertex=True)


def _without_nulls(value: object) -> object:
    """The value without the object members that are `null`: unset, to a proto parser."""
    if isinstance(value, dict):
        return {name: _without_nulls(item) for name, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request the Gemini API
    takes."""
    return REQUEST.check(_without_nulls(body))


def validate_vertex(body: object) -> list[str]:
    """`validate`, for Vertex AI."""
    return VERTEX_REQUEST.check(_without_nulls(body))
