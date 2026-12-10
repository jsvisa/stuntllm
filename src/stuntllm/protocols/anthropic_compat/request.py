"""Reading an Anthropic Messages request, shared by the protocols that use the shape.

Anthropic Messages and Bedrock's InvokeModel both take the Messages body. What a request says
is read here once, into the common description `core` works with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.core.directives import last_turn
from stuntllm.core.plan import ReasoningRequest, RequestDescription

THINKING_TYPES = ("enabled", "adaptive")
"""The `thinking.type` values that turn the model's thinking on."""


def thinking_enabled(body: Mapping[str, Any]) -> bool:
    thinking = body.get("thinking")
    return isinstance(thinking, Mapping) and thinking.get("type") in THINKING_TYPES


def describe(
    protocol: str,
    operation: str,
    model: str,
    body: Mapping[str, Any],
    *,
    stream: bool = False,
) -> RequestDescription:
    """The common description of a Messages request.

    A body marker may sit in the last user turn, or else in the request's `metadata`.
    """
    return RequestDescription(
        protocol=protocol,
        operation=operation,
        model=model,
        stream=stream,
        reasoning=ReasoningRequest(enabled=thinking_enabled(body)),
        body_markers=(last_turn(body.get("messages")), body.get("metadata")),
    )
