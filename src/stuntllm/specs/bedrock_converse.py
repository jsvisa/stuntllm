"""The Amazon Bedrock Converse request, as the API reference defines `/model/{id}/converse`.

The anchor is the `ConverseInput` of the Bedrock Runtime API. Converse validates strictly:
a name that is no member of a structure comes back as a `ValidationException` in Bedrock's
own words — `The field 'top_k' is not a member of inferenceConfig. Valid fields:
maxTokens, temperature, topP, stopSequences.` — and the model-generic parameters are the
reason that message matters: `topK` exists only inside `additionalModelRequestFields`, and
a gateway that lifts it into `inferenceConfig` sends a field the API refuses. This schema
refuses the same names in the same words. Converse takes `top_k`-free sampling — the
inferenceConfig holds `maxTokens`, `temperature`, `topP` and `stopSequences` and nothing
else — and the converse-stream route reads the same body, with one guardrail member more.
"""

from __future__ import annotations

from stuntllm.specs import Node, anything, array, boolean, integer, mapping, number, string
from stuntllm.specs.tool_pairing import converse_problems

UNKNOWN = "The field '{name}' is not a member of {parent}. Valid fields: {valid}."
MISSING = "Malformed input request: {where}: missing field '{name}'."
"""Bedrock's wordings, from the ValidationException a Converse call answers a stranger with."""

UNKNOWN_TOP = "Malformed input request: {where}: unknown field '{name}'."
"""The wording at the body's top level, where there is no member to name."""


def _record(fields: dict[str, Node], required: tuple[str, ...] = ()) -> Node:
    """A Bedrock structure: strict names, Bedrock's words for a stranger or a gap."""
    return mapping(fields, required=required, unknown=UNKNOWN, missing=MISSING)


def _union(fields: dict[str, Node]) -> Node:
    """A content block: several members, exactly one set. The schema checks the names and
    types of whichever are present; one-of enforcement stays the API's own deeper rule."""
    return _record(fields)


S3_LOCATION = _record({"uri": string(), "bucketOwner": string()})

IMAGE_SOURCE = _record({"bytes": string(), "s3Location": S3_LOCATION})
"""An image's bytes (base64) or its place in S3: the source takes either shape."""

IMAGE = _record(
    {
        "format": string(enum=("jpeg", "png", "gif", "webp")),
        "source": IMAGE_SOURCE,
        "error": anything(),
    },
    required=("format", "source"),
)

DOCUMENT = _record(
    {
        "format": string(enum=("pdf", "csv", "doc", "docx", "xls", "xlsx", "html", "md", "txt")),
        "name": string(),
        "context": string(),
        "citations": anything(),
        "source": _record(
            {
                "bytes": string(),
                "s3Location": S3_LOCATION,
                "text": string(),
                "content": array(_record({"text": string()})),
            }
        ),
    },
    required=("name", "source"),
)

VIDEO = _record(
    {
        "format": string(enum=("mkv", "mov", "mp4", "webm")),
        "source": _record({"bytes": string(), "s3Location": S3_LOCATION}),
    },
    required=("format", "source"),
)

TOOL_RESULT_CONTENT = _union(
    {
        "json": anything(),
        "text": string(),
        "image": IMAGE,
        "document": DOCUMENT,
        "video": VIDEO,
        "searchResult": anything(),
    }
)

TOOL_USE = _record(
    {"toolUseId": string(), "name": string(), "input": anything(), "type": string()},
    required=("toolUseId", "name", "input"),
)

TOOL_RESULT = _record(
    {
        "toolUseId": string(),
        "content": array(TOOL_RESULT_CONTENT),
        "status": string(enum=("success", "error")),
        "type": string(),
    },
    required=("toolUseId", "content"),
)

CACHE_POINT = _record({"type": string(enum=("default",)), "ttl": string()}, required=("type",))

REASONING = _union(
    {
        "reasoningText": _record({"text": string(), "signature": string()}),
        "redactedContent": string(),
    }
)

CONTENT_BLOCK = _union(
    {
        "text": string(),
        "image": IMAGE,
        "document": DOCUMENT,
        "video": VIDEO,
        "audio": anything(),
        "toolUse": TOOL_USE,
        "toolResult": TOOL_RESULT,
        "toolAddition": anything(),
        "toolRemoval": anything(),
        "citationsContent": anything(),
        "searchResult": anything(),
        "guardContent": anything(),
        "cachePoint": CACHE_POINT,
        "reasoningContent": REASONING,
    }
)
"""A ContentBlock: the members a block may carry, as the service model names them. One of
them is set; the newer, still-moving blocks (`audio`, `searchResult`, the citations and
tool-history members) are named but not yet constrained."""

MESSAGE = _record(
    {
        "role": string(enum=("user", "assistant")),
        "content": array(CONTENT_BLOCK),
    },
    required=("role", "content"),
)

SYSTEM_BLOCK = _union({"text": string(), "guardContent": mapping({}), "cachePoint": CACHE_POINT})

INFERENCE_CONFIG = _record(
    {
        "maxTokens": integer(minimum=1),
        "temperature": number(minimum=0, maximum=1),
        "topP": number(minimum=0, maximum=1),
        "stopSequences": array(string()),
    }
)
"""The model-generic sampling parameters, exactly four of them: the message the real API
gives a fifth one — `top_k` among them — is what this schema repeats."""

TOOL_SPEC = _record(
    {
        "name": string(),
        "description": string(),
        "inputSchema": _record({"json": anything()}),
        "strict": boolean(),
    },
    required=("name", "inputSchema"),
)

TOOL_CONFIG = _record(
    {
        "tools": array(
            _record(
                {
                    "toolSpec": TOOL_SPEC,
                    "cachePoint": CACHE_POINT,
                    "systemTool": anything(),
                }
            )
        ),
        "toolChoice": _record(
            {
                "auto": mapping({}),
                "any": mapping({}),
                "tool": _record({"name": string()}, required=("name",)),
            }
        ),
    },
    required=("tools",),
)

GUARDRAIL_FIELDS = {
    "guardrailIdentifier": string(),
    "guardrailVersion": string(),
    "trace": string(),
}
GUARDRAIL = _record(GUARDRAIL_FIELDS)
STREAM_GUARDRAIL = _record({**GUARDRAIL_FIELDS, "streamProcessingMode": string()})
"""`converse-stream` alone says how the guardrail reads the stream."""

REQUEST = mapping(
    {
        "messages": array(MESSAGE),
        "system": array(SYSTEM_BLOCK),
        "inferenceConfig": INFERENCE_CONFIG,
        "toolConfig": TOOL_CONFIG,
        "guardrailConfig": GUARDRAIL,
        "additionalModelRequestFields": anything(),
        "additionalModelResponseFieldPaths": array(string()),
        "outputConfig": _record({"effort": string(), "textFormat": anything()}),
        "performanceConfig": _record({"latency": string()}),
        "promptVariables": mapping({}, additional=anything()),
        "requestMetadata": mapping({}),
        "projectIdentifier": string(),
        "serviceTier": _record({"type": string()}, required=("type",)),
    },
    required=("messages",),
    unknown=UNKNOWN_TOP,
    missing=MISSING,
)
"""The ConverseRequest, whole — `modelId` rides the path, not the body. One body member is
required: `messages`, the conversation. The members left `anything()` are the ones a
schema should keep naming without yet constraining."""


STREAM_REQUEST = mapping(
    {**REQUEST.fields, "guardrailConfig": STREAM_GUARDRAIL},
    required=("messages",),
    unknown=UNKNOWN_TOP,
    missing=MISSING,
)
"""The ConverseStreamRequest: Converse's, with the stream's own guardrail member."""


def validate_stream(body: object) -> list[str]:
    """Every way a `converse-stream` request fails the reference."""
    return STREAM_REQUEST.check(body) or converse_problems(body)


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request Bedrock takes."""
    return REQUEST.check(body) or converse_problems(body)
