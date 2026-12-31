"""The OpenAI Chat Completions request, as the API reference defines `/chat/completions`.

The anchor is OpenAI's API reference for Create chat completion: the parameters, their
types and ranges (`temperature` a number in [0, 2], `top_logprobs` an integer in [0, 20]),
the message roles, and the parameters that are not parameters — OpenAI answers
`Unrecognized request argument supplied` for a name it does not know, so this schema
refuses one too. The mock shares this schema with the Azure route, whose body is the same
document behind a deployment path.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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

ROLE = string(enum=("developer", "system", "user", "assistant", "tool", "function"))
"""The roles a message may carry: the reference's `role` enum, `function` the legacy one."""

UNKNOWN = "Unrecognized request argument supplied: {name}"
MISSING = "Missing required parameter: '{name}'"
"""OpenAI's wordings: an argument it does not know, a required one the request omits."""

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""Every value `reasoning_effort` takes somewhere. Which a model takes is the model's own
business, not the schema's: "supported values are model-dependent and can include" these
(https://developers.openai.com/api/docs/guides/reasoning, "Reasoning effort")."""

CUSTOM_CALL = mapping(
    {"id": string(), "type": string(enum=("custom",)), "custom": anything()},
    required=("id", "type", "custom"),
)
"""A call of a custom tool, whose input is free text and not a function's arguments."""

FUNCTION_CALL = mapping(
    {
        "id": string(),
        "type": string(enum=("function",)),
        "function": mapping({"name": string(), "arguments": string()}, required=("name",)),
    },
    required=("id", "type", "function"),
)

TOOL_CALL = Node(either=(FUNCTION_CALL, CUSTOM_CALL))
"""One call the assistant asks for: an id, its type, and the function or the custom tool."""

CONTENT_PART = mapping(
    {
        "type": string(),
        "text": string(),
        "image_url": mapping({"url": string(), "detail": string(enum=("auto", "low", "high"))}),
        "input_audio": mapping({"data": string(), "format": string()}),
        "file": mapping({"file_id": string(), "filename": string(), "file_data": string()}),
        "refusal": string(),
        "prompt_cache_breakpoint": anything(),
    },
    required=("type",),
)
"""One part of a multi-part `content`: the reference's content part, `type` leading."""

PREDICTED_PART = mapping(
    {"type": string(), "text": string(), "prompt_cache_breakpoint": anything()},
    required=("type",),
)
"""One part of a predicted output: text only."""

RESPONSE_FORMAT = mapping(
    {
        "type": string(enum=("text", "json_object", "json_schema")),
        "json_schema": mapping(
            {
                "name": string(),
                "description": string(),
                "schema": anything(),
                "strict": boolean(),
            }
        ),
    },
    required=("type",),
)

TOOL = Node(
    either=(
        mapping(
            {
                "type": string(enum=("function",)),
                "function": mapping(
                    {
                        "name": string(),
                        "description": string(),
                        "parameters": anything(),
                        "strict": boolean(),
                    },
                    required=("name",),
                ),
            },
            required=("type", "function"),
        ),
        mapping(
            {"type": string(enum=("custom",)), "custom": anything()},
            required=("type", "custom"),
        ),
    )
)

TOOL_CHOICE = nullable(
    string(enum=("none", "auto", "required")),
    mapping(
        {
            "type": string(enum=("function",)),
            "function": mapping({"name": string()}, required=("name",)),
        }
    ),
    mapping({"type": string(enum=("custom",)), "custom": anything()}),
    mapping({"type": string(enum=("allowed_tools",)), "allowed_tools": anything()}),
)
"""`none`, `auto`, `required`, or an object naming a function, a custom tool or a set of them."""

MESSAGE = mapping(
    {
        "role": ROLE,
        "content": nullable(string(), array(CONTENT_PART)),
        "name": string(),
        "tool_calls": array(TOOL_CALL),
        "tool_call_id": string(),
        "audio": anything(),
        "function_call": anything(),
        "refusal": nullable(string()),
    },
    required=("role",),
    unknown=UNKNOWN,
    missing=MISSING,
)
"""One message of the conversation. `content` may be null where the spec allows it — an
assistant message that carries `tool_calls` and no text."""

WEB_SEARCH_OPTIONS = mapping(
    {
        "search_context_size": string(enum=("low", "medium", "high")),
        "user_location": mapping(
            {
                "type": string(enum=("approximate",)),
                "approximate": mapping(
                    {
                        "city": string(),
                        "country": string(),
                        "region": string(),
                        "timezone": string(),
                    }
                ),
            },
            required=("type",),
            unknown=UNKNOWN,
            missing=MISSING,
        ),
    },
    unknown=UNKNOWN,
    missing=MISSING,
)
"""Web search: how much context to fetch, and roughly where to fetch it for."""

REQUEST = mapping(
    {
        "model": string(),
        "messages": array(MESSAGE),
        "store": boolean(),
        "metadata": mapping({}, additional=string()),
        "temperature": number(minimum=0, maximum=2),
        "top_p": number(minimum=0, maximum=1),
        "n": integer(minimum=1),
        "stop": nullable(string(), array(string())),
        "max_tokens": integer(minimum=1),
        "max_completion_tokens": integer(minimum=1),
        "presence_penalty": number(minimum=-2, maximum=2),
        "frequency_penalty": number(minimum=-2, maximum=2),
        "logit_bias": mapping({}, additional=integer(minimum=-100, maximum=100)),
        "logprobs": boolean(),
        "top_logprobs": integer(minimum=0, maximum=20),
        "user": string(),
        "seed": integer(),
        "service_tier": string(enum=("auto", "default", "flex", "priority")),
        "parallel_tool_calls": boolean(),
        "response_format": RESPONSE_FORMAT,
        "tools": array(TOOL),
        "tool_choice": TOOL_CHOICE,
        "reasoning_effort": string(enum=EFFORTS),
        "stream": boolean(),
        "stream_options": mapping({"include_usage": boolean(), "include_obfuscation": boolean()}),
        "safety_identifier": string(),
        "prompt_cache_key": string(),
        "modalities": array(string(enum=("text", "audio"))),
        "verbosity": string(enum=("low", "medium", "high")),
        "prediction": mapping(
            {
                "type": string(enum=("content",)),
                "content": nullable(string(), array(PREDICTED_PART)),
            },
            required=("type", "content"),
            unknown=UNKNOWN,
            missing=MISSING,
        ),
        "web_search_options": WEB_SEARCH_OPTIONS,
        # Named from OpenAI's OpenAPI file (the nightly spec diff); not constrained here.
        "audio": anything(),
        "function_call": anything(),
        "functions": anything(),
        "moderation": anything(),
        "prompt_cache_options": anything(),
        "prompt_cache_retention": anything(),
    },
    required=("model", "messages"),
    unknown=UNKNOWN,
    missing=MISSING,
)
"""The Create chat completion request, whole. Two fields are required: which model, and
what the conversation is."""


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request OpenAI takes."""
    return REQUEST.check(body)


REASONING_CONTENT = nullable(string())
"""The reasoning of an earlier answer, passed back on its `assistant` message. It is no field of
OpenAI's. DeepSeek documents it as a string or null, wants it back when the request carries
`tools`, and ignores it otherwise (https://api-docs.deepseek.com/guides/thinking_mode,
https://api-docs.deepseek.com/api/create-chat-completion)."""

THINKING = nullable(
    mapping(
        {"type": string(enum=("enabled", "disabled"))},
        required=("type",),
        additional=anything(),
        missing=MISSING,
    )
)
"""DeepSeek's switch for thinking mode, no field of OpenAI's: an object whose `type` is
`enabled` or `disabled`, or null (https://api-docs.deepseek.com/api/create-chat-completion).
The page says nothing of other keys in the object, so they are taken."""


def validate_with_reasoning(body: object) -> list[str]:
    """`validate`, for a model that takes what DeepSeek's thinking mode adds to a request:
    `thinking`, and `reasoning_content` on `assistant` messages. On a message of any other role
    the latter name is still unknown."""
    if not isinstance(body, Mapping):
        return validate(body)
    problems: list[str] = []
    if "thinking" in body:
        problems.extend(THINKING.at("$.thinking").check(body["thinking"]))
        body = {key: item for key, item in body.items() if key != "thinking"}
    if not isinstance(body.get("messages"), list):
        return [*validate(body), *problems]
    messages: list[Any] = []
    for index, message in enumerate(body["messages"]):
        if (
            isinstance(message, Mapping)
            and message.get("role") == "assistant"
            and "reasoning_content" in message
        ):
            where = f"$.messages[{index}].reasoning_content"
            problems.extend(REASONING_CONTENT.at(where).check(message["reasoning_content"]))
            message = {key: item for key, item in message.items() if key != "reasoning_content"}
        messages.append(message)
    return [*validate({**body, "messages": messages}), *problems]


AZURE_REQUEST = mapping(
    {**REQUEST.fields},
    required=("messages",),
    unknown=UNKNOWN,
    missing=MISSING,
)
"""The same document on Azure's deployment paths: the deployment names the model there, so
the body may omit it — Azure's v1 paths take it back, and this schema lets both."""


def validate_azure(body: object) -> list[str]:
    """Every way an Azure chat body fails the reference: the model may ride the path."""
    return AZURE_REQUEST.check(body)
