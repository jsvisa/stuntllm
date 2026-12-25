"""The Anthropic Messages request, as the API reference defines `/v1/messages`.

The anchor is Anthropic's Messages API reference: `model`, `max_tokens` and `messages`
required; `temperature` a number in [0, 1] — a range Anthropic constrains harder than
OpenAI's; content blocks told apart by their `type`, each with the fields that type
takes; `tool_choice` an object with a `type` of `auto`, `any`, `tool` or `none`, never a
bare string. A name the reference does not know is refused, as the real API refuses one.
The same message body travels on Bedrock's InvokeModel route, one `anthropic_version`
field in front.
"""

from __future__ import annotations

from stuntllm.specs import (
    Node,
    anything,
    array,
    boolean,
    discriminated,
    integer,
    mapping,
    nullable,
    number,
    string,
)
from stuntllm.specs.context_management import CONTEXT_MANAGEMENT
from stuntllm.specs.context_management import problems as context_problems
from stuntllm.specs.system_messages import problems as system_problems
from stuntllm.specs.tool_pairing import problems as pairing_problems

CACHE_CONTROL = nullable(mapping({"type": string(enum=("ephemeral",)), "ttl": string()}))
"""The prompt-caching mark a block may carry. The SDK types it as optional: `null` too."""

UNKNOWN = "{where}: Extra inputs are not permitted"
MISSING = "{where}: Field required"
"""Anthropic's wordings, pydantic v2's own: the dotted place (`messages.1.content.0.text`),
then what is wrong there. Current api.anthropic.com answers in exactly these words."""

OTHER_BLOCKS = (
    "advisor_tool_result",
    "bash_code_execution_tool_result",
    "code_execution_tool_result",
    "compaction",
    "fallback",
    "mcp_tool_listing",
    "mcp_tool_result",
    "mcp_tool_use",
    "server_tool_use",
    "text_editor_code_execution_tool_result",
    "tool_addition",
    "tool_removal",
    "tool_search_tool_result",
    "web_fetch_tool_result",
    "web_search_tool_result",
)
"""Block types the SDK's types name whose fields are not held here: mostly what a server tool
answered, sent back in the next turn."""

CONTENT_BLOCK = discriminated(
    "type",
    {
        **{name: mapping({"type": string()}, additional=anything()) for name in OTHER_BLOCKS},
        "search_result": mapping(
            {
                "type": string(enum=("search_result",)),
                "source": string(),
                "title": string(),
                "content": array(anything()),
                "citations": anything(),
                "cache_control": CACHE_CONTROL,
            },
            required=("type", "source", "title", "content"),
        ),
        "text": mapping(
            {
                "type": string(enum=("text",)),
                "text": string(),
                "cache_control": CACHE_CONTROL,
                "citations": anything(),
            },
            required=("type", "text"),
        ),
        "image": mapping(
            {
                "type": string(enum=("image",)),
                "source": mapping(
                    {
                        "type": string(enum=("base64", "url", "file")),
                        "media_type": string(),
                        "data": string(),
                        "url": string(),
                        "file_id": string(),
                    },
                    required=("type",),
                ),
                "cache_control": CACHE_CONTROL,
                "transformations": anything(),
            },
            required=("type", "source"),
        ),
        "tool_use": mapping(
            {
                "type": string(enum=("tool_use",)),
                "id": string(),
                "name": string(),
                "input": anything(),
                "cache_control": anything(),
                "caller": anything(),
                "toolset_name": anything(),
            },
            required=("type", "id", "name", "input"),
        ),
        "tool_result": mapping(
            {
                "type": string(enum=("tool_result",)),
                "tool_use_id": string(),
                "content": nullable(string(), array(anything())),
                "is_error": boolean(),
                "cache_control": CACHE_CONTROL,
                "status": anything(),
                "toolset_name": anything(),
            },
            required=("type", "tool_use_id"),
        ),
        "thinking": mapping(
            {
                "type": string(enum=("thinking",)),
                "thinking": string(),
                "signature": string(),
            },
            required=("type",),
        ),
        "container_upload": mapping(
            {
                "type": string(enum=("container_upload",)),
                "file_id": string(),
                "cache_control": CACHE_CONTROL,
            },
            required=("type", "file_id"),
        ),
        "redacted_thinking": mapping(
            {"type": string(enum=("redacted_thinking",)), "data": string()},
            required=("type", "data"),
        ),
        "document": mapping(
            {
                "type": string(enum=("document",)),
                "source": mapping(
                    {
                        "type": string(),
                        "media_type": string(),
                        "data": string(),
                        "url": string(),
                        "file_id": string(),
                        "content": anything(),
                    },
                    required=("type",),
                ),
                "title": nullable(string()),
                "cache_control": CACHE_CONTROL,
                "citations": anything(),
                "context": anything(),
                "transformations": anything(),
            },
            required=("type", "source"),
        ),
    },
)
"""A block of a `content` list, told apart by its `type`; each type takes its own fields."""

CONTENT = nullable(string(), array(CONTENT_BLOCK))
"""A message's `content`: a plain string or a list of blocks."""

MESSAGE = mapping(
    {
        "role": string(enum=("user", "assistant", "system")),
        "content": CONTENT,
        # A system message's own; `system_messages` says what they take and on which role.
        "clear_at": anything(),
        "output_config": anything(),
    },
    # `content` is for `system_messages` to ask for: a system message may leave it out.
    required=("role",),
    unknown=UNKNOWN,
    missing=MISSING,
)

SERVER_TOOL_TYPES = (
    "advisor_20260301",
    "bash_20241022",
    "bash_20250124",
    "code_execution_20250522",
    "code_execution_20250825",
    "code_execution_20260120",
    "code_execution_20260521",
    "browser_toolset_20260801",
    "memory_20250818",
    "computer_20241022",
    "computer_20250124",
    "computer_20251124",
    "computer_toolset_20260801",
    "mcp_toolset",
    "text_editor_20241022",
    "text_editor_20250124",
    "text_editor_20250429",
    "text_editor_20250728",
    "web_search_20250305",
    "web_fetch_20250910",
    "web_search_20260209",
    "web_fetch_20260209",
    "web_fetch_20260309",
    "web_search_20260318",
    "web_fetch_20260318",
    "tool_search_tool_bm25_20251119",
    "tool_search_tool_bm25",
    "tool_search_tool_regex_20251119",
    "tool_search_tool_regex",
    "wait_20261101",
)
"""The tool families of Anthropic's own, as the SDK's types name them."""

SERVER_TOOL_FIELDS = (
    "allowed_callers",
    "allowed_domains",
    "blocked_domains",
    "citations",
    "configs",
    "defer_loading",
    "eager_input_streaming",
    "input_examples",
    "max_characters",
    "max_content_tokens",
    "max_uses",
    "max_wait_seconds",
    "response_inclusion",
    "strict",
    "url_sources",
    "use_cache",
    "user_location",
    "display_height_px",
    "display_number",
    "display_width_px",
)
"""What a tool is configured with beside its name and schema; not constrained here."""

OWN_TOOL_FIELDS = (
    "caching",
    "default_config",
    "enable_zoom",
    "max_tokens",
    "mcp_server_name",
    "model",
    "tools",
)
"""What only a tool of Anthropic's own is configured with."""

_TOOL_FIELDS = {
    "name": string(),
    "description": string(),
    "input_schema": anything(),
    "type": nullable(string()),
    "cache_control": CACHE_CONTROL,
    **{name: anything() for name in SERVER_TOOL_FIELDS},
}

TOOL = Node(
    either=(
        mapping(_TOOL_FIELDS, required=("name", "input_schema"), unknown=UNKNOWN, missing=MISSING),
        # A tool of Anthropic's own says its family, and brings no schema.
        mapping(
            {
                **_TOOL_FIELDS,
                **{name: anything() for name in OWN_TOOL_FIELDS},
                "type": string(enum=SERVER_TOOL_TYPES),
            },
            required=("type",),
            unknown=UNKNOWN,
            missing=MISSING,
        ),
    )
)
"""A tool definition: the name, and the JSON schema of what it takes. Anthropic's own
`type` is `custom`; the other types name tool families."""

TOOL_CHOICE = mapping(
    {
        "type": string(enum=("auto", "any", "tool", "none")),
        "name": string(),
        "disable_parallel_tool_use": boolean(),
    },
    required=("type",),
)

METADATA = mapping({"user_id": nullable(string())})

THINKING = mapping(
    {
        "type": string(enum=("enabled", "disabled", "adaptive")),
        "budget_tokens": integer(),
        "display": nullable(string()),
        # Behind a beta: the vendor rules refuse it where the request does not name the beta.
        "block_binding": anything(),
    },
    required=("type",),
    unknown=UNKNOWN,
    missing=MISSING,
)
"""Extended thinking's switch: on, off, or the model's call, with the token budget."""

OUTPUT_FORMAT = mapping(
    {
        "type": string(enum=("json_schema",)),
        "schema": anything(),
    },
    required=("type", "schema"),
    unknown=UNKNOWN,
    missing=MISSING,
)
"""Structured outputs: the JSON schema an answer must satisfy, `{type, schema}` flat —
not OpenAI's nested `json_schema: {name, schema}` wrapper a gateway might carry over."""

OUTPUT_CONFIG = mapping(
    {
        "effort": nullable(string(enum=("low", "medium", "high", "xhigh", "max"))),
        "format": nullable(OUTPUT_FORMAT),
        "task_budget": anything(),
    },
    unknown=UNKNOWN,
    missing=MISSING,
)
"""Per-message effort: how hard the model works on this one answer, with structured
outputs riding beside it as `format`. The ladder is Anthropic's own, low through max;
whether a model takes the field at all is the model's business, as with every field here."""

REQUEST = (
    mapping(
        {
            "model": string(),
            "messages": array(MESSAGE),
            "max_tokens": integer(minimum=1),
            "metadata": METADATA,
            "service_tier": string(enum=("auto", "standard_only")),
            "stop_sequences": array(string()),
            "stream": boolean(),
            "system": nullable(string(), array(CONTENT_BLOCK)),
            "temperature": number(minimum=0, maximum=1),
            "thinking": THINKING,
            "top_k": integer(),
            "top_p": number(minimum=0, maximum=1),
            "tools": array(TOOL),
            "tool_choice": TOOL_CHOICE,
            "output_format": OUTPUT_FORMAT,
            "output_config": OUTPUT_CONFIG,
            "cache_control": CACHE_CONTROL,
            "context_management": CONTEXT_MANAGEMENT,
            "container": anything(),
            "diagnostics": anything(),
            "inference_geo": nullable(string()),
            "speed": nullable(string()),
            "user_profile_id": nullable(string()),
            "workspace_id": nullable(string()),
        },
        required=("model", "max_tokens", "messages"),
        unknown=UNKNOWN,
        missing=MISSING,
    )
    .styled(True)
    .at("")
)
"""The Create a Message request, whole. Three fields are required: which model, how long
an answer may be, and what the conversation is. `service_tier` is the Priority Tier
switch, `auto` or `standard_only`. Its paths read pydantic's way — `messages.1.content.0`
— because that is the place Anthropic's refusals name."""


def _checked(request: Node, body: object) -> list[str]:
    """The schema's problems, or else those no schema can say: of the `system` messages among
    the turns, between the context edits, and between tool calls and their results."""
    return (
        request.check(body)
        or system_problems(body)
        or context_problems(body)
        or pairing_problems(body)
    )


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request Anthropic takes."""
    return _checked(REQUEST, body)


COUNT_REQUEST = (
    mapping(
        {
            "model": string(),
            "messages": array(MESSAGE),
            "system": nullable(string(), array(CONTENT_BLOCK)),
            "tools": array(TOOL),
            "tool_choice": TOOL_CHOICE,
            "thinking": THINKING,
            "metadata": METADATA,
            "cache_control": CACHE_CONTROL,
            "output_config": OUTPUT_CONFIG,
            "context_management": CONTEXT_MANAGEMENT,
            "speed": nullable(string()),
            "user_profile_id": nullable(string()),
            "workspace_id": nullable(string()),
        },
        required=("model", "messages"),
        unknown=UNKNOWN,
        missing=MISSING,
    )
    .styled(True)
    .at("")
)
"""The Count tokens request: the Messages input the count covers — the conversation, the
system prompt, the tools — and none of an answer's shape: no `max_tokens`, no sampling,
no `stream`. What the model may not see, the count does not take."""


def validate_count(body: object) -> list[str]:
    """Every way a count_tokens body fails the reference."""
    return _checked(COUNT_REQUEST, body)


INVOKE_BETA_FIELDS = (
    "billing_policy",
    "compaction",
    "fallback_credit_token",
    "fallbacks",
    "mcp_servers",
    "thread",
)
"""What the SDK's beta request has beside the Messages request; not constrained here."""

INVOKE_REQUEST = (
    mapping(
        {
            **{n: node for n, node in REQUEST.fields.items() if n not in ("model", "stream")},
            "anthropic_version": string(enum=("bedrock-2023-05-31",)),
            "anthropic_beta": array(string()),
            **{name: anything() for name in INVOKE_BETA_FIELDS},
        },
        required=("anthropic_version", "max_tokens", "messages"),
        unknown=UNKNOWN,
        missing=MISSING,
    )
    .styled(True)
    .at("")
)
"""The body of Claude on Bedrock's InvokeModel
(https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-request-response.md):
the Messages request with an `anthropic_version` in front. The model is in the path and a
stream is asked for by the route, so neither `model` nor `stream` is a field: the SDK takes
both out before it sends. Every other Messages field is taken, since no refusal of one by
Bedrock is verified, whether or not Bedrock's table lists it."""


def validate_invoke(body: object) -> list[str]:
    """Every way an InvokeModel body fails: the Messages request, versioned."""
    return _checked(INVOKE_REQUEST, body)


VERTEX_REQUEST = (
    mapping(
        {**REQUEST.fields, "anthropic_version": string()},
        required=("anthropic_version", "max_tokens", "messages"),
        unknown=UNKNOWN,
        missing=MISSING,
    )
    .styled(True)
    .at("")
)
"""The same request on Vertex AI's `rawPredict` route: an `anthropic_version` in front and
no `model` to require, since the path carries it (the model's whole resource ends in
`:rawPredict`). The version is Vertex's own, `vertex-2023-10-16`
(https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/use-claude)."""


def validate_vertex(body: object) -> list[str]:
    """Every way a `rawPredict` body fails: the Messages request, versioned, model-less."""
    return _checked(VERTEX_REQUEST, body)
