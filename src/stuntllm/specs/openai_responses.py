"""The OpenAI Responses request, as OpenAI's OpenAPI file defines `POST /responses`.

The anchor is `CreateResponse` of https://github.com/openai/openai-openapi, read on
2026-12-23, and the wording of the Responses API's refusals as users have published them:
`Unknown parameter: 'input[0].x'.` and `Missing required parameter: 'input[1].id'.`
(https://github.com/openai/codex/issues/30161,
https://github.com/github/copilot-cli/issues/5735), with the field's path written as the API
writes it.

The names at the top of the body are all the spec's, and another is refused. Below the top,
this is strict only where the shape is settled: a message item, a function tool, a named
JSON schema. The item types and tool types grow with every release, so an item that is not a
message and a tool that is not a function may hold anything, and so may the members written
`anything()`. Every optional field also takes an explicit null. The nightly spec diff
(`tools/spec_drift.py`) reports a field the vendor adds.
"""

from __future__ import annotations

from stuntllm.specs import (
    Node,
    anything,
    array,
    boolean,
    integer,
    mapping,
    nullable,
    number,
    string,
)

UNKNOWN = "Unknown parameter: '{where}'."
MISSING = "Missing required parameter: '{where}'."
"""The Responses API's wordings for a name it does not know and one the request omits."""

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""Every effort some model takes; which a model takes is the model's business."""

SUMMARIES = ("auto", "concise", "detailed")


def _record(fields: dict[str, Node], required: tuple[str, ...] = ()) -> Node:
    """An object that holds only these names."""
    return mapping(fields, required=required, unknown=UNKNOWN, missing=MISSING)


def _open(fields: dict[str, Node], required: tuple[str, ...] = ()) -> Node:
    """An object whose named fields are checked, and which may hold any other."""
    return mapping(
        fields, required=required, additional=anything(), unknown=UNKNOWN, missing=MISSING
    )


def _enum(*values: str) -> Node:
    return nullable(string(enum=values))


CONTENT_PART = _open({"type": string()}, required=("type",))
"""One part of a message's content: `input_text`, `input_image`, `output_text` and the rest."""

MESSAGE = _record(
    {
        "role": string(enum=("user", "assistant", "system", "developer")),
        "content": Node(either=(string(), array(CONTENT_PART))),
        "type": string(enum=("message",)),
        "id": nullable(string()),
        "status": nullable(string()),
        "phase": nullable(string()),
    },
    required=("role", "content"),
)
"""A message of the conversation, as a client writes one or as an earlier answer held it."""

ITEM = _open({"type": nullable(string())})
"""Any other input item: a function call and its output, reasoning, a reference and more."""

FUNCTION_TOOL = _open(
    {
        "type": string(),
        "name": string(),
        "description": nullable(string()),
        "parameters": anything(),
        "strict": nullable(boolean()),
    },
    required=("name",),
)
"""A function, whose `name` sits beside its `type`: Chat Completions nests it under
`function`, and the Responses API refuses that."""

TOOL = _open({"type": string()}, required=("type",))

TOOL_CHOICE = nullable(
    string(enum=("none", "auto", "required")),
    _open({"type": string()}, required=("type",)),
)

FORMAT = _open({"type": string(enum=("text", "json_schema", "json_object"))}, required=("type",))

JSON_SCHEMA_FORMAT = _record(
    {
        "type": string(),
        "name": string(),
        "schema": anything(),
        "description": nullable(string()),
        "strict": nullable(boolean()),
    },
    required=("type", "name", "schema"),
)

TEXT = nullable(_record({"format": nullable(FORMAT), "verbosity": _enum("low", "medium", "high")}))

REASONING = nullable(
    _record(
        {
            "effort": _enum(*EFFORTS),
            "summary": _enum(*SUMMARIES),
            "generate_summary": _enum(*SUMMARIES),
            "context": nullable(string()),
            "mode": nullable(string()),
            "experimental": anything(),
        }
    )
)

REQUEST = _record(
    {
        "model": nullable(string()),
        "input": nullable(string(), array(Node(kinds=(dict,)))),
        "instructions": nullable(string()),
        "max_output_tokens": nullable(integer(minimum=16)),
        "temperature": nullable(number(minimum=0, maximum=2)),
        "top_p": nullable(number(minimum=0, maximum=1)),
        "top_logprobs": nullable(integer(minimum=0, maximum=20)),
        "stream": nullable(boolean()),
        "stream_options": anything(),
        "store": nullable(boolean()),
        "background": nullable(boolean()),
        "metadata": nullable(mapping({}, additional=string())),
        "tools": nullable(array(Node(kinds=(dict,)))),
        "tool_choice": TOOL_CHOICE,
        "parallel_tool_calls": nullable(boolean()),
        "max_tool_calls": nullable(integer()),
        "text": TEXT,
        "reasoning": REASONING,
        "include": nullable(array(string())),
        "truncation": _enum("auto", "disabled"),
        "previous_response_id": nullable(string()),
        "conversation": anything(),
        "context_management": anything(),
        "prompt": anything(),
        "user": nullable(string()),
        "safety_identifier": nullable(string()),
        "prompt_cache_key": nullable(string()),
        "prompt_cache_retention": nullable(string()),
        "prompt_cache_options": anything(),
        "service_tier": nullable(string()),
        "moderation": anything(),
        # Named from OpenAI's OpenAPI file; not constrained here.
        "access_programs": anything(),
        "background_options": anything(),
        "storage_routing": anything(),
        "image": anything(),
        # Sent by OpenAI's Codex CLI to the API, and not in the OpenAPI file.
        "client_metadata": nullable(mapping({}, additional=string())),
    }
).at("")
"""The Create response request. No field is required: a stored prompt may stand for the model
and the input, so the API's own rules for those are not said here."""


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request OpenAI takes."""
    problems = REQUEST.check(body)
    if not isinstance(body, dict):
        return problems
    items = body.get("input")
    if isinstance(items, list):
        for index, item in enumerate(items):
            if isinstance(item, dict):
                message = "role" in item and item.get("type") in (None, "message")
                shape = MESSAGE if message or item.get("type") == "message" else ITEM
                problems += shape.at(f"input[{index}]").check(item)
    tools = body.get("tools")
    if isinstance(tools, list):
        for index, tool in enumerate(tools):
            if isinstance(tool, dict):
                shape = FUNCTION_TOOL if tool.get("type") == "function" else TOOL
                problems += shape.at(f"tools[{index}]").check(tool)
    text = body.get("text")
    given = text.get("format") if isinstance(text, dict) else None
    if isinstance(given, dict) and given.get("type") == "json_schema":
        problems += JSON_SCHEMA_FORMAT.at("text.format").check(given)
    return problems
