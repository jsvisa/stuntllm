"""Reading a Bedrock Runtime request and building a Converse answer."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from stuntllm.core import jsonio, signatures
from stuntllm.core.directives import last_turn
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import (
    CacheStyle,
    PromptPart,
    ReasoningRequest,
    RequestDescription,
    ResponsePlan,
    Shape,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    forced_call,
    pieces,
    shape_reader,
)
from stuntllm.core.signatures import sign
from stuntllm.protocols.bedrock_runtime import http

THINKING_TYPES = ("enabled", "adaptive")
"""Claude's `thinking.type` values that turn thinking on, as passed in
`additionalModelRequestFields`."""

STOP_REASONS: dict[StopReason, str] = {
    StopReason.END_TURN: "end_turn",
    StopReason.TOOL_CALLS: "tool_use",
    StopReason.CONTENT_FILTER: "content_filtered",
    # `StopReason` in botocore's bedrock-runtime service model.
    StopReason.MAX_TOKENS: "max_tokens",
}


def thinking_enabled(body: Mapping[str, Any]) -> bool:
    fields = body.get("additionalModelRequestFields")
    if not isinstance(fields, Mapping):
        return False
    thinking = fields.get("thinking")
    return isinstance(thinking, Mapping) and thinking.get("type") in THINKING_TYPES


@shape_reader
def shape_of(body: Mapping[str, Any]) -> Shape | None:
    """What a Converse request forces: a `toolChoice` of `any` or `tool`, which wins, or the
    schema of `outputConfig.textFormat`, which Converse takes as a string
    (`JsonSchemaDefinition` in botocore's bedrock-runtime model)."""
    config = body.get("toolConfig")
    choice = config.get("toolChoice") if isinstance(config, Mapping) else None
    if isinstance(config, Mapping) and isinstance(choice, Mapping):
        named = choice.get("tool")
        if "any" in choice or isinstance(named, Mapping):
            given = config.get("tools")
            specs = [
                tool["toolSpec"]
                for tool in (given if isinstance(given, list) else [])
                if isinstance(tool, Mapping) and isinstance(tool.get("toolSpec"), Mapping)
            ]
            tools = []
            for spec in specs:
                schema = spec.get("inputSchema")
                tools.append(
                    (spec.get("name"), schema.get("json") if isinstance(schema, Mapping) else None)
                )
            names = (named.get("name"),) if isinstance(named, Mapping) else None
            return forced_call(tools, names)
    value: object = body.get("outputConfig")
    for key in ("textFormat", "structure", "jsonSchema", "schema"):
        value = value.get(key) if isinstance(value, Mapping) else None
    if not isinstance(value, str):
        return None
    try:
        return Shape(json_schema=json.loads(value))
    except (ValueError, RecursionError):
        return None


def describe(
    protocol: str,
    operation: str,
    model: str,
    body: Mapping[str, Any],
    *,
    stream: bool = False,
) -> RequestDescription:
    """The common description of a Converse request.

    A body marker may sit in the last user turn, or else in `requestMetadata`.
    """
    return RequestDescription(
        protocol=protocol,
        operation=operation,
        model=model,
        stream=stream,
        reasoning=ReasoningRequest(enabled=thinking_enabled(body)),
        prompt=prompt_parts(body),
        binding=signatures.prefix_of(protocol, body),
        cache_style=CacheStyle.BREAKPOINTS,
        shape=shape_of(body),
        body_markers=(last_turn(body.get("messages")), body.get("requestMetadata")),
    )


def usage_of(plan: ResponsePlan) -> dict[str, Any]:
    """Converse's usage. The cache counts are reported only when there was a cache."""
    counted = plan.usage
    usage: dict[str, Any] = {
        "inputTokens": counted.input_tokens,
        "outputTokens": counted.output_tokens,
        "totalTokens": counted.input_tokens + counted.output_tokens,
    }
    if counted.cache_read_tokens:
        usage["cacheReadInputTokens"] = counted.cache_read_tokens
    if counted.cache_write_tokens:
        usage["cacheWriteInputTokens"] = counted.cache_write_tokens
    return usage


def content_of(plan: ResponsePlan, *, streamed: bool = False) -> list[dict[str, Any]]:
    """The blocks of the assistant's message: reasoning, text and tool uses, in the plan's order.

    A tool use's `input` is the object, or with `streamed` the text of it, which the stream
    sends in fragments (`ToolUseBlockDelta.input` is a string in botocore's model).
    """
    blocks: list[dict[str, Any]] = []
    for block in plan.blocks:
        if isinstance(block, ThinkingBlock):
            blocks.append(
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": block.text,
                            "signature": sign(block.text, plan.request.binding),
                        }
                    }
                }
            )
        elif isinstance(block, TextBlock):
            blocks.append({"text": block.text})
        elif isinstance(block, ToolCallBlock):
            blocks.append(
                {
                    "toolUse": {
                        "toolUseId": block.wire_id("toolu_"),
                        "name": block.name,
                        "input": block.arguments if streamed else block.arguments_object,
                    }
                }
            )
    return blocks


def response_of(plan: ResponsePlan) -> dict[str, Any]:
    """A complete ConverseResponse."""
    return {
        "output": {
            "message": {"role": "assistant", "content": content_of(plan)},
        },
        "stopReason": STOP_REASONS[plan.stop],
        "usage": usage_of(plan),
        "metrics": {"latencyMs": 5},
    }


def events_of(plan: ResponsePlan) -> list[tuple[str, dict[str, Any]]]:
    """The events of a Converse stream as `(event type, payload)`, in the service's order.

    Text, reasoning and tool arguments arrive in deltas of a few characters. The usage comes in
    the last event, `metadata`.
    """
    stream: list[tuple[str, dict[str, Any]]] = [("messageStart", {"role": "assistant"})]
    for index, block in enumerate(content_of(plan, streamed=True)):
        at = {"contentBlockIndex": index}
        if "text" in block:
            # `start` names a tool use or a result; for text the event carries the index only.
            stream.append(("contentBlockStart", at))
            stream.extend(
                ("contentBlockDelta", {**at, "delta": {"text": piece}})
                for piece in pieces(block["text"])
            )
        elif "reasoningContent" in block:
            reasoning = block["reasoningContent"]["reasoningText"]
            stream.append(("contentBlockStart", at))
            stream.extend(
                ("contentBlockDelta", {**at, "delta": {"reasoningContent": {"text": piece}}})
                for piece in pieces(reasoning["text"])
            )
            stream.append(
                (
                    "contentBlockDelta",
                    {**at, "delta": {"reasoningContent": {"signature": reasoning["signature"]}}},
                )
            )
        else:
            tool = block["toolUse"]
            start = {"toolUse": {"toolUseId": tool["toolUseId"], "name": tool["name"]}}
            stream.append(("contentBlockStart", {**at, "start": start}))
            stream.extend(
                ("contentBlockDelta", {**at, "delta": {"toolUse": {"input": piece}}})
                for piece in pieces(tool["input"])
            )
        stream.append(("contentBlockStop", at))
    stream.append(("messageStop", {"stopReason": STOP_REASONS[plan.stop]}))
    stream.append(("metadata", {"usage": usage_of(plan), "metrics": {"latencyMs": 5}}))
    return stream


def count_tokens_of(plan: ResponsePlan) -> dict[str, Any]:
    """What `count-tokens` answers: the input count of the plan's usage."""
    return {"inputTokens": plan.usage.input_tokens}


def stream_exception(kind: ErrorKind) -> bytes:
    """The exception a Converse stream raises in the middle of itself."""
    return http.stream_exception(kind)


BREAKPOINT = "cachePoint"
"""The block, or the key of a tool, with which a Converse request marks a cache breakpoint."""


def prompt_parts(body: Mapping[str, Any]) -> tuple[PromptPart, ...]:
    """The prompt as Bedrock caches it: tools, then system, then the messages, one part per
    content block. A `cachePoint` on a tool marks that tool; as a block it marks the block
    before it."""
    parts: list[PromptPart] = []
    tool_config = body.get("toolConfig")
    tools = tool_config.get("tools") if isinstance(tool_config, Mapping) else None
    parts.extend(
        PromptPart(text=jsonio.canonical(_unmarked(tool)), breakpoint=BREAKPOINT in tool)
        for tool in tools or []
        if isinstance(tool, Mapping)
    )
    system = body.get("system")
    parts.extend(
        PromptPart(text=jsonio.canonical(_unmarked(block)), breakpoint=BREAKPOINT in block)
        for block in (system if isinstance(system, list) else [])
        if isinstance(block, Mapping)
    )
    messages = body.get("messages")
    for number, message in enumerate(messages if isinstance(messages, list) else []):
        content = message.get("content") if isinstance(message, Mapping) else None
        role = message.get("role") if isinstance(message, Mapping) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, Mapping):
                continue
            if set(block) == {BREAKPOINT}:
                # The point itself is not content: it marks what comes before it.
                if parts:
                    parts[-1] = PromptPart(text=parts[-1].text, breakpoint=True)
                continue
            where = {"m": number, "role": role, **_unmarked(block)}
            parts.append(PromptPart(text=jsonio.canonical(where), breakpoint=BREAKPOINT in block))
    return tuple(parts)


def _unmarked(value: Any) -> Any:
    """A block without its breakpoints: the mark says what to cache, it is not prompt content."""
    if isinstance(value, Mapping):
        return {key: _unmarked(item) for key, item in value.items() if key != BREAKPOINT}
    if isinstance(value, list):
        return [_unmarked(item) for item in value]
    return value
