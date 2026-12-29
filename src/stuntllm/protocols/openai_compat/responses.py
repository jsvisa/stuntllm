"""Responses API bodies and events, built from a response plan."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import (
    ResponsePlan,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    pieces,
)
from stuntllm.protocols.openai_compat.errors import ERROR_MESSAGES
from stuntllm.protocols.openai_compat.request import ResponsesRequest
from stuntllm.transports import sse

STATUSES: dict[StopReason, str] = {
    StopReason.END_TURN: "completed",
    StopReason.TOOL_CALLS: "completed",
    StopReason.CONTENT_FILTER: "incomplete",
    StopReason.MAX_TOKENS: "incomplete",
}

INCOMPLETE: dict[StopReason, str] = {
    StopReason.CONTENT_FILTER: "content_filter",
    StopReason.MAX_TOKENS: "max_output_tokens",
}
"""`incomplete_details.reason` of an incomplete response (`IncompleteDetails` in the `openai`
SDK, `types/responses/response.py`). What status the output items of a cut response carry is
not published: they stay `completed` (INFERRED)."""

FAILED: dict[ErrorKind, str] = {
    ErrorKind.OVERLOADED: "server_error",
    ErrorKind.SERVER_ERROR: "server_error",
    ErrorKind.RATE_LIMIT: "rate_limit_exceeded",
}


def items_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The output items: reasoning, a message, and function calls, in the plan's order."""
    items: list[dict[str, Any]] = []
    for block in plan.blocks:
        if isinstance(block, ThinkingBlock):
            summary = (
                [{"type": "summary_text", "text": block.text}]
                if plan.request.reasoning.summary
                else []
            )
            items.append({"type": "reasoning", "id": f"rs_{block.id}", "summary": summary})
        elif isinstance(block, TextBlock):
            items.append(
                {
                    "type": "message",
                    "id": f"msg_{block.id}",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": block.text, "annotations": []}],
                }
            )
        elif isinstance(block, ToolCallBlock):
            items.append(
                {
                    "type": "function_call",
                    "id": f"fc_{block.id}",
                    "call_id": block.wire_id("call_"),
                    "name": block.name,
                    "arguments": block.arguments,
                    "status": "completed",
                }
            )
    return items


def usage_of(plan: ResponsePlan) -> dict[str, Any]:
    """The Responses API's usage: the same counts as Chat Completions under its own names."""
    counted = plan.usage
    return {
        "input_tokens": counted.input_tokens,
        "input_tokens_details": {
            "cached_tokens": counted.cache_read_tokens,
            "cache_write_tokens": counted.cache_write_tokens,
        },
        "output_tokens": counted.output_tokens,
        "output_tokens_details": {"reasoning_tokens": counted.reasoning_tokens},
        "total_tokens": counted.input_tokens + counted.output_tokens,
    }


def response_object(
    plan: ResponsePlan,
    status: str,
    *,
    items: Sequence[dict[str, Any]] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A Response object. An answer that is not complete yet has no output and no usage."""
    finished = status in ("completed", "incomplete")
    return {
        "id": f"resp_{plan.id}",
        "object": "response",
        "created_at": float(plan.created_at),
        "status": status,
        "error": error,
        "incomplete_details": {"reason": INCOMPLETE[plan.stop]} if status == "incomplete" else None,
        "instructions": _echo(plan).get("instructions"),
        "model": plan.request.model,
        "output": items if items is not None else items_of(plan) if finished else [],
        "usage": usage_of(plan) if finished else None,
        # A response always says what tools it had, asked for or not.
        "tools": [],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        **{key: value for key, value in _echo(plan).items() if key != "instructions"},
        **_state(plan),
    }


def _state(plan: ResponsePlan) -> dict[str, Any]:
    """What the Response object says of its state. `background` is always false: the mock
    answers at once whatever the request asked, and does not claim work it did not do."""
    request = plan.request
    if not isinstance(request, ResponsesRequest):
        return {}
    return {
        "previous_response_id": request.previous_response_id,
        "store": request.store,
        "background": False,
    }


def _echo(plan: ResponsePlan) -> dict[str, Any]:
    request = plan.request
    return request.echo if isinstance(request, ResponsesRequest) else {}


def events(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The events of a Responses stream, numbered from 0, in the API's order.

    Every output item is announced when it is added and repeated whole when it is done; text,
    reasoning summary and function arguments arrive in deltas of a few characters.
    """
    created = response_object(plan, "in_progress")
    complete = response_object(plan, STATUSES[plan.stop])
    stream: list[dict[str, Any]] = [
        {"type": "response.created", "response": created},
        {"type": "response.in_progress", "response": created},
    ]
    for index, item in enumerate(complete["output"]):
        stream.extend(_item_events(index, item, plan))
    final = "response.completed" if complete["status"] == "completed" else "response.incomplete"
    stream.append({"type": final, "response": complete})
    return [
        {
            "type": event["type"],
            "sequence_number": number,
            **{k: v for k, v in event.items() if k != "type"},
        }
        for number, event in enumerate(stream)
    ]


def _item_events(index: int, item: dict[str, Any], plan: ResponsePlan) -> list[dict[str, Any]]:
    kind = item["type"]
    where = {"output_index": index, "item_id": item["id"]}
    stream: list[dict[str, Any]] = []
    if kind == "message":
        text = item["content"][0]["text"]
        stream.append(
            {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {**item, "status": "in_progress", "content": []},
            }
        )
        part = {"type": "output_text", "text": "", "annotations": []}
        at = {**where, "content_index": 0}
        stream.append({"type": "response.content_part.added", **at, "part": part})
        stream.extend(
            {"type": "response.output_text.delta", **at, "delta": piece, "logprobs": []}
            for piece in pieces(text)
        )
        done = {"type": "response.output_text.done", **at, "text": text, "logprobs": []}
        stream.append(done)
        stream.append({"type": "response.content_part.done", **at, "part": {**part, "text": text}})
    elif kind == "reasoning":
        stream.append(
            {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {**item, "summary": []},
            }
        )
        for summary_index, summary in enumerate(item["summary"]):
            at = {**where, "summary_index": summary_index}
            empty = {"type": "summary_text", "text": ""}
            stream.append({"type": "response.reasoning_summary_part.added", **at, "part": empty})
            stream.extend(
                {"type": "response.reasoning_summary_text.delta", **at, "delta": piece}
                for piece in pieces(summary["text"])
            )
            stream.append(
                {"type": "response.reasoning_summary_text.done", **at, "text": summary["text"]}
            )
            stream.append({"type": "response.reasoning_summary_part.done", **at, "part": summary})
    else:
        stream.append(
            {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {**item, "arguments": "", "status": "in_progress"},
            }
        )
        stream.extend(
            {"type": "response.function_call_arguments.delta", **where, "delta": piece}
            for piece in pieces(item["arguments"])
        )
        stream.append(
            {
                "type": "response.function_call_arguments.done",
                **where,
                "arguments": item["arguments"],
            }
        )
    stream.append({"type": "response.output_item.done", "output_index": index, "item": item})
    return stream


def failed_event(plan: ResponsePlan, kind: ErrorKind, sequence_number: int) -> dict[str, Any]:
    """`response.failed`: a stream that already started ends in an error."""
    error = {"code": FAILED.get(kind, "server_error"), "message": ERROR_MESSAGES[kind]}
    failed = response_object(plan, "failed", items=[], error=error)
    return {"type": "response.failed", "sequence_number": sequence_number, "response": failed}


def frame(event: dict[str, Any]) -> bytes:
    """One Responses stream event, with its name on an `event:` line."""
    return sse.frame(event, event["type"])
