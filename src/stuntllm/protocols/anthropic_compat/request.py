"""Reading an Anthropic Messages request, shared by the protocols that use the shape.

Anthropic Messages and Bedrock's InvokeModel both take the Messages body. What a request says
is read here once, into the common description `core` works with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.core import signatures
from stuntllm.core.directives import last_turn
from stuntllm.core.plan import (
    CacheStyle,
    ReasoningRequest,
    RequestDescription,
    Shape,
    forced_call,
    shape_reader,
)
from stuntllm.protocols.anthropic_compat import context_editing
from stuntllm.protocols.anthropic_compat.prompt import prompt_parts

__all__ = ["MessagesRequest", "describe", "prompt_parts", "thinking_enabled"]

THINKING_TYPES = ("enabled", "adaptive")
"""The `thinking.type` values that turn the model's thinking on."""


class MessagesRequest(RequestDescription):
    """A Messages request, with what its context edits did to the prompt."""

    applied_edits: tuple[dict[str, Any], ...] | None = None
    """What the answer's `context_management.applied_edits` lists; None when the request has no
    `context_management`."""
    cleared_tokens: int = 0
    """How many tokens of the request's prompt the edits took out."""


def thinking_enabled(body: Mapping[str, Any]) -> bool:
    thinking = body.get("thinking")
    return isinstance(thinking, Mapping) and thinking.get("type") in THINKING_TYPES


@shape_reader
def shape_of(body: Mapping[str, Any]) -> Shape | None:
    """What a Messages request forces: a `tool_choice` of `any` or `tool`, which wins, or a
    `json_schema` format, in `output_config.format` or the older `output_format`.

    Only a custom tool, one with an `input_schema`, can be answered: a server tool's call is
    not the client's to read.
    """
    choice = body.get("tool_choice")
    kind = choice.get("type") if isinstance(choice, Mapping) else None
    if isinstance(choice, Mapping) and kind in ("any", "tool"):
        given = body.get("tools")
        tools = [
            (tool.get("name"), tool["input_schema"])
            for tool in (given if isinstance(given, list) else [])
            if isinstance(tool, Mapping) and "input_schema" in tool
        ]
        return forced_call(tools, None if kind == "any" else (choice.get("name"),))
    config = body.get("output_config")
    written = config.get("format") if isinstance(config, Mapping) else None
    written = written or body.get("output_format")
    if isinstance(written, Mapping) and written.get("type") == "json_schema":
        return Shape(json_schema=written.get("schema"))
    return None


def describe(
    protocol: str,
    operation: str,
    model: str,
    body: Mapping[str, Any],
    *,
    stream: bool = False,
) -> MessagesRequest:
    """The common description of a Messages request.

    A body marker may sit in the last user turn, or else in the request's `metadata`. The
    prompt is the one the model reads, after the context edits; markers and signatures go by
    the request as sent, since the client keeps the whole conversation.
    """
    edited = context_editing.apply(body)
    return MessagesRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        stream=stream,
        reasoning=ReasoningRequest(enabled=thinking_enabled(body)),
        prompt=prompt_parts(edited.body),
        binding=signatures.prefix_of(protocol, body),
        cache_style=CacheStyle.BREAKPOINTS,
        body_markers=(last_turn(body.get("messages")), body.get("metadata")),
        shape=shape_of(body),
        applied_edits=edited.applied,
        cleared_tokens=edited.cleared_tokens,
    )
