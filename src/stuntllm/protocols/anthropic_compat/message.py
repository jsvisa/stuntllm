"""Anthropic Messages bodies and events, built from a response plan.

The Messages shape is served as it is by Anthropic Messages, and with another framing by
Bedrock's InvokeModel. Both codecs build their answers from here, so the same plan gives the
same message on either.
"""

from __future__ import annotations

from typing import Any

from stuntllm.core.directives import Iteration
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import (
    ResponsePlan,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    pieces,
)
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.signatures import sign
from stuntllm.protocols.anthropic_compat.request import MessagesRequest

STOP_REASONS: dict[StopReason, str] = {
    StopReason.END_TURN: "end_turn",
    StopReason.TOOL_CALLS: "tool_use",
    StopReason.CONTENT_FILTER: "refusal",
    # `StopReason` in the `anthropic` SDK (`types/stop_reason.py`).
    StopReason.MAX_TOKENS: "max_tokens",
}

ERRORS: dict[ErrorKind, tuple[int, str]] = {
    ErrorKind.INVALID_REQUEST: (400, "invalid_request_error"),
    ErrorKind.UNAUTHORIZED: (401, "authentication_error"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "invalid_request_error"),
    ErrorKind.RATE_LIMIT: (429, "rate_limit_error"),
    ErrorKind.SERVER_ERROR: (500, "api_error"),
    ErrorKind.OVERLOADED: (529, "overloaded_error"),
    ErrorKind.USAGE_LIMIT: (429, "rate_limit_error"),
}
"""`(status, type)` of each error kind, as Anthropic reports it."""

ERROR_MESSAGES: dict[ErrorKind, str] = {
    ErrorKind.INVALID_REQUEST: "Invalid request.",
    ErrorKind.UNAUTHORIZED: "invalid x-api-key",
    ErrorKind.CONTEXT_TOO_LONG: "prompt is too long: 215000 tokens > 200000 maximum",
    ErrorKind.RATE_LIMIT: (
        "This request would exceed your organization's rate limit of 50000 input tokens per "
        "minute. For details, refer to: https://docs.claude.com/en/api/rate-limits."
    ),
    ErrorKind.SERVER_ERROR: "Internal server error",
    ErrorKind.OVERLOADED: "Overloaded",
    ErrorKind.USAGE_LIMIT: (
        "This request would exceed your plan's usage limit. You can upgrade your plan or wait "
        "for the limit to reset."
    ),
}
"""What each error says when the server gives no more precise text."""

RATE_LIMIT_NAMES: tuple[RateLimitHeader, ...] = (
    ("anthropic-ratelimit-requests-limit", "requests", "limit"),
    ("anthropic-ratelimit-requests-remaining", "requests", "remaining"),
    ("anthropic-ratelimit-tokens-limit", "tokens", "limit"),
    ("anthropic-ratelimit-tokens-remaining", "tokens", "remaining"),
    ("anthropic-ratelimit-input-tokens-limit", "input_tokens", "limit"),
    ("anthropic-ratelimit-input-tokens-remaining", "input_tokens", "remaining"),
    ("anthropic-ratelimit-output-tokens-limit", "output_tokens", "limit"),
    ("anthropic-ratelimit-output-tokens-remaining", "output_tokens", "remaining"),
)
"""Anthropic's rate-limit response headers, each with what it limits."""

RATE_LIMIT_VALUES = (
    "1000",
    "999",
    "80000",
    "79990",
    "80000",
    "79990",
    "16000",
    "15995",
)
"""Their placeholder values until a test sets others."""

RATE_LIMIT_HEADERS: tuple[tuple[str, str], ...] = tuple(
    (name, value) for (name, _, _), value in zip(RATE_LIMIT_NAMES, RATE_LIMIT_VALUES, strict=True)
)

USAGE_HEADERS: tuple[RateLimitHeader, ...] = (
    ("anthropic-ratelimit-unified-5h-utilization", "five_hour", "utilization"),
    ("anthropic-ratelimit-unified-5h-reset", "five_hour", "reset"),
    ("anthropic-ratelimit-unified-7d-utilization", "seven_day", "utilization"),
    ("anthropic-ratelimit-unified-7d-reset", "seven_day", "reset"),
)
"""Anthropic's subscription-usage response headers, sent when a test sets a window's values."""


def error_body(kind: ErrorKind, message: str | None = None) -> dict[str, Any]:
    """An error in Anthropic's format."""
    return {
        "type": "error",
        "error": {
            "type": ERRORS[kind][1],
            "message": message or ERROR_MESSAGES[kind],
        },
    }


def usage(plan: ResponsePlan, *, output_tokens: int | None = None) -> dict[str, Any]:
    """The usage object.

    `output_tokens` replaces the plan's count, as the first event of a stream does.
    """
    counted = plan.usage
    usage_object: dict[str, Any] = {
        "input_tokens": counted.input_tokens,
        "cache_creation_input_tokens": counted.cache_write_tokens,
        "cache_read_input_tokens": counted.cache_read_tokens,
        "output_tokens": counted.output_tokens if output_tokens is None else output_tokens,
    }
    if plan.directive.iterations:
        usage_object["iterations"] = [
            iteration_usage(iteration) for iteration in plan.directive.iterations
        ]
    return usage_object


def iteration_usage(iteration: Iteration) -> dict[str, Any]:
    """One inner inference's counts, in the field names the usage object uses."""
    counted: dict[str, Any] = {"type": iteration.type}
    if iteration.model is not None:
        counted["model"] = iteration.model
    counted.update(
        {
            "input_tokens": iteration.input,
            "output_tokens": iteration.output,
            "cache_read_input_tokens": iteration.cache_read,
            "cache_creation_input_tokens": iteration.cache_write,
        }
    )
    return counted


def content(plan: ResponsePlan, *, streamed: bool = False) -> list[dict[str, Any]]:
    """The reply's content blocks: thinking, text and tool use, in the plan's order.

    A tool use's `input` is the object. With `streamed` it is the text of it, which a stream
    sends in fragments and a test may have written as no object at all.
    """
    blocks: list[dict[str, Any]] = []
    for block in plan.blocks:
        if isinstance(block, ThinkingBlock):
            blocks.append(
                {
                    "type": "thinking",
                    "thinking": block.text,
                    "signature": sign(block.text, plan.request.binding),
                }
            )
        elif isinstance(block, TextBlock):
            blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolCallBlock):
            blocks.append(
                {
                    "type": "tool_use",
                    "id": block.wire_id("toolu_"),
                    "name": block.name,
                    "input": block.arguments if streamed else block.arguments_object,
                }
            )
    return blocks


def message(plan: ResponsePlan, *, streamed: bool = False) -> dict[str, Any]:
    """A complete Message; with `streamed`, the one `events` cuts into its events."""
    complete: dict[str, Any] = {
        "id": f"msg_{plan.id}",
        "type": "message",
        "role": "assistant",
        "model": plan.request.model,
        "content": content(plan, streamed=streamed),
        "stop_reason": STOP_REASONS[plan.stop],
        "stop_sequence": None,
        "usage": usage(plan),
    }
    complete.update(context_management(plan))
    return complete


def context_management(plan: ResponsePlan) -> dict[str, Any]:
    """The `context_management` of an answer, as a key to merge in: none for a request that
    sent no such field. An empty list where no edit changed anything is the mock's inference."""
    request = plan.request
    if not isinstance(request, MessagesRequest) or request.applied_edits is None:
        return {}
    return {"context_management": {"applied_edits": list(request.applied_edits)}}


def events(plan: ResponsePlan) -> list[tuple[str, dict[str, Any]]]:
    """The stream of a Message as `(event name, data)` pairs, in the order Anthropic sends them.

    The input side of the usage arrives in `message_start` and the final output count in
    `message_delta`. Text, thinking and tool arguments arrive in deltas of a few characters,
    so a client's assembly of them is exercised.
    """
    complete = message(plan, streamed=True)
    started = {
        **complete,
        "content": [],
        "stop_reason": None,
        "usage": usage(plan, output_tokens=1),
    }
    started["usage"].pop("iterations", None)
    started.pop("context_management", None)
    stream: list[tuple[str, dict[str, Any]]] = [("message_start", {"message": started})]
    for index, block in enumerate(complete["content"]):
        kind = block["type"]
        if kind == "thinking":
            opening: dict[str, Any] = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": piece} for piece in pieces(block["thinking"])
            ]
            deltas.append({"type": "signature_delta", "signature": block["signature"]})
        elif kind == "text":
            opening = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": piece} for piece in pieces(block["text"])]
        else:
            opening = {**block, "input": {}}
            deltas = [
                {"type": "input_json_delta", "partial_json": piece}
                for piece in pieces(block["input"])
            ]
        stream.append(("content_block_start", {"index": index, "content_block": opening}))
        if index == 0:
            stream.append(("ping", {}))
        stream.extend(("content_block_delta", {"index": index, "delta": delta}) for delta in deltas)
        stream.append(("content_block_stop", {"index": index}))
    final: dict[str, Any] = {"output_tokens": plan.usage.output_tokens}
    if plan.directive.iterations:
        final = usage(plan)
    stream.append(
        (
            "message_delta",
            {
                "delta": {"stop_reason": complete["stop_reason"], "stop_sequence": None},
                "usage": final,
                **context_management(plan),
            },
        )
    )
    stream.append(("message_stop", {}))
    return [(name, {"type": name, **data}) for name, data in stream]


def count_tokens_body(plan: ResponsePlan) -> dict[str, Any]:
    """What `count_tokens` answers: the whole prompt, cached parts included. With
    `context_management`, also the count before the edits: that one plus what they cleared."""
    counted = plan.usage
    total = counted.input_tokens + counted.cache_read_tokens + counted.cache_write_tokens
    body: dict[str, Any] = {"input_tokens": total}
    request = plan.request
    if isinstance(request, MessagesRequest) and request.applied_edits is not None:
        body["context_management"] = {"original_input_tokens": total + request.cleared_tokens}
    return body
