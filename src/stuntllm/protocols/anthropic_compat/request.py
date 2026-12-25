"""Reading an Anthropic Messages request, shared by the protocols that use the shape.

Anthropic Messages and Bedrock's InvokeModel both take the Messages body. What a request says
is read here once, into the common description `core` works with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.core import jsonio, signatures
from stuntllm.core.directives import last_turn
from stuntllm.core.plan import CacheStyle, PromptPart, ReasoningRequest, RequestDescription
from stuntllm.specs.system_messages import renders_nothing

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
        prompt=prompt_parts(body),
        binding=signatures.prefix_of(protocol, body),
        cache_style=CacheStyle.BREAKPOINTS,
        body_markers=(last_turn(body.get("messages")), body.get("metadata")),
    )


BREAKPOINT = "cache_control"
"""The key with which an Anthropic request marks a block as a cache breakpoint."""


def prompt_parts(body: Mapping[str, Any]) -> tuple[PromptPart, ...]:
    """The prompt as Anthropic caches it: tools, then system, then the messages, one part per
    content block, each carrying the request's own breakpoint if it has one."""
    parts: list[PromptPart] = []
    parts.extend(
        PromptPart(text=jsonio.canonical(_unmarked(tool)), breakpoint=BREAKPOINT in tool)
        for tool in body.get("tools") or []
        if isinstance(tool, Mapping)
    )
    system = body.get("system")
    if isinstance(system, str):
        parts.append(PromptPart(text=jsonio.canonical({"type": "text", "text": system})))
    elif isinstance(system, list):
        parts.extend(
            PromptPart(text=jsonio.canonical(_unmarked(block)), breakpoint=BREAKPOINT in block)
            for block in system
            if isinstance(block, Mapping)
        )
    messages = body.get("messages")
    turns = messages if isinstance(messages, list) else []
    for number, message in enumerate(turns):
        if renders_nothing(turns, number):
            continue
        content = message.get("content") if isinstance(message, Mapping) else None
        role = message.get("role") if isinstance(message, Mapping) else None
        if isinstance(content, str):
            block = {"m": number, "role": role, "type": "text", "text": content}
            parts.append(PromptPart(text=jsonio.canonical(block)))
        elif isinstance(content, list):
            parts.extend(
                PromptPart(
                    text=jsonio.canonical({"m": number, "role": role, **_unmarked(block)}),
                    breakpoint=BREAKPOINT in block,
                )
                for block in content
                if isinstance(block, Mapping)
            )
    return tuple(parts)


def _unmarked(value: Any) -> Any:
    """A block without its breakpoints: the mark says what to cache, it is not prompt content."""
    if isinstance(value, Mapping):
        return {key: _unmarked(item) for key, item in value.items() if key != BREAKPOINT}
    if isinstance(value, list):
        return [_unmarked(item) for item in value]
    return value
