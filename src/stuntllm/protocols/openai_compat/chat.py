"""Chat Completions bodies, built from a response plan."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from stuntllm.core.plan import ResponsePlan, StopReason, TextBlock, ToolCallBlock, pieces
from stuntllm.core.usage import Usage

FINISH_REASONS: dict[StopReason, str] = {
    StopReason.END_TURN: "stop",
    StopReason.TOOL_CALLS: "tool_calls",
    StopReason.CONTENT_FILTER: "content_filter",
    # `Choice.finish_reason` in the `openai` SDK (`types/chat/chat_completion.py`).
    StopReason.MAX_TOKENS: "length",
}


NAMED_STOPS = ("openai_chat", "azure_openai")
"""OpenAI's own Chat Completions, where a forced named function is said to end with `stop`."""


def finish_of(plan: ResponsePlan) -> str:
    """The `finish_reason`. A shaped call of a function the request forced by name ends with
    `stop`: OpenAI's earlier function calling guide said so of every forced call, `required`
    too, the current guide is silent, and the reference says `tool_calls` "if the model called
    a tool". INFERRED; `required` keeps `tool_calls`, and so does a scripted call."""
    shape = plan.request.shape
    if (
        plan.stop is StopReason.TOOL_CALLS
        and plan.request.shaped
        and shape is not None
        and shape.named
        and plan.request.protocol in NAMED_STOPS
    ):
        return "stop"
    return FINISH_REASONS[plan.stop]


def text_of(plan: ResponsePlan) -> str:
    return "".join(block.text for block in plan.blocks if isinstance(block, TextBlock))


def calls_of(plan: ResponsePlan) -> Sequence[ToolCallBlock]:
    return tuple(block for block in plan.blocks if isinstance(block, ToolCallBlock))


def usage_of(usage: Usage) -> dict[str, Any]:
    """Chat Completions' usage: the prompt count includes what the cache read and wrote."""
    prompt_details: dict[str, Any] = {"cached_tokens": usage.cache_read_tokens}
    if usage.cache_write_tokens:
        prompt_details["cache_write_tokens"] = usage.cache_write_tokens
    return {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
        "prompt_tokens_details": prompt_details,
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    }


def fingerprint(plan: ResponsePlan) -> str:
    """The `system_fingerprint` every chat completion carries: the mock's own, per answer."""
    return f"fp_{plan.id[:10]}"


def message_of(plan: ResponsePlan) -> dict[str, Any]:
    """The assistant's message; its content is null when it only calls tools."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": text_of(plan),
        "refusal": None,
    }
    calls = calls_of(plan)
    if calls or plan.stop is StopReason.CONTENT_FILTER:
        # A message that only calls tools, or whose content was filtered, carries no content.
        message["content"] = message["content"] or None
        message["tool_calls"] = [
            {
                "id": call.wire_id("call_"),
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in calls
        ]
    return message


def completion(plan: ResponsePlan) -> dict[str, Any]:
    """A complete `chat.completion`."""
    return {
        "id": f"chatcmpl-{plan.id}",
        "object": "chat.completion",
        "created": plan.created_at,
        "model": plan.request.model,
        "system_fingerprint": fingerprint(plan),
        "choices": [
            {
                "index": 0,
                "message": message_of(plan),
                "logprobs": None,
                "finish_reason": finish_of(plan),
            }
        ],
        "usage": usage_of(plan.usage),
    }


def chunks(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The `chat.completion.chunk`s of a stream, in the order OpenAI sends them.

    Text and tool arguments arrive in deltas of a few characters. The usage comes in a chunk
    of its own, with no choices, and only when the request asked for it with `include_usage`.
    """
    base = {
        "id": f"chatcmpl-{plan.id}",
        "object": "chat.completion.chunk",
        "created": plan.created_at,
        "model": plan.request.model,
        "system_fingerprint": fingerprint(plan),
    }

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
        return {**base, "choices": [choice]}

    sent = [chunk({"role": "assistant", "content": ""})]
    sent.extend(chunk({"content": piece}) for piece in pieces(text_of(plan)))
    for index, call in enumerate(calls_of(plan)):
        opening = {
            "index": index,
            "id": call.wire_id("call_"),
            "type": "function",
            "function": {"name": call.name, "arguments": ""},
        }
        sent.append(chunk({"tool_calls": [opening]}))
        sent.extend(
            chunk({"tool_calls": [{"index": index, "function": {"arguments": piece}}]})
            for piece in pieces(call.arguments)
        )
    sent.append(chunk({}, finish_of(plan)))
    if plan.request.include_usage:
        sent.append({**base, "choices": [], "usage": usage_of(plan.usage)})
    return sent
