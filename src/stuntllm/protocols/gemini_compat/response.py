"""The `generateContent` answer and its stream, built from a response plan.

An answer has one candidate whose parts are the reply's blocks in the plan's order: text, a
thought (a text part marked `thought`), a function call or a picture. The usage comes in
`usageMetadata`, the candidate ends with a finish reason, and a complete answer says which
model gave it and has an id of its own.

A stream is a list of the same answers: each carries one part of the candidate, and the last
one carries no part, the finish reason and the usage.

A content filter has two shapes here, and the directive's output count tells them apart. With
`output: 0` nothing was generated, which is what the API answers when it blocks the prompt: a
`promptFeedback` object that names the reason, and no candidate at all. Otherwise the model
started an answer that safety cut short: one candidate whose finish reason is `SAFETY`.
"""

from __future__ import annotations

import base64
from typing import Any, Final

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import (
    ImageBlock,
    ResponsePlan,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    pieces,
)
from stuntllm.core.usage import Usage
from stuntllm.protocols.gemini_compat import http
from stuntllm.transports import samples

FINISH_REASONS: Final[dict[StopReason, str]] = {
    StopReason.END_TURN: "STOP",
    # Gemini ends with STOP after a function call as well: the calls are in the parts.
    StopReason.TOOL_CALLS: "STOP",
    StopReason.CONTENT_FILTER: "SAFETY",
    # `FinishReason` in the `google-genai` SDK (`types.py`).
    StopReason.MAX_TOKENS: "MAX_TOKENS",
}

FILTERED: Final[tuple[dict[str, Any], ...]] = (
    {"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "NEGLIGIBLE"},
    {"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH", "blocked": True},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "probability": "NEGLIGIBLE"},
)
"""The safety ratings of a filtered answer: one category was blocked, the others were not."""


def sign(seed: str) -> str:
    """A thought signature for `seed`: opaque, and recognisable as the mock's."""
    return base64.b64encode(f'{{"stuntllm":"{seed}"}}'.encode()).decode()


def prompt_was_blocked(plan: ResponsePlan) -> bool:
    """Whether the answer says the prompt was blocked, rather than its end filtered."""
    return plan.stop is StopReason.CONTENT_FILTER and plan.usage.output_tokens == 0


def carries_only_pictures(plan: ResponsePlan) -> bool:
    """Whether the answer is one picture or more, and nothing beside."""
    return bool(plan.blocks) and all(isinstance(block, ImageBlock) for block in plan.blocks)


def usage_of(usage: Usage, *, image_output: bool = False) -> dict[str, Any]:
    """`usageMetadata`: the prompt, the answer and the thoughts counted apart.

    The thoughts are part of the output in the directive and a count of their own here. A
    prompt count includes what the cache served, which is a detail of it, as it is everywhere.
    Gemini reports no cache write: its implicit cache is not written by a request.
    """
    thoughts = min(usage.reasoning_tokens, usage.output_tokens)
    candidates = usage.output_tokens - thoughts
    counted: dict[str, Any] = {"promptTokenCount": usage.input_tokens}
    if usage.cache_read_tokens:
        counted["cachedContentTokenCount"] = usage.cache_read_tokens
    counted["candidatesTokenCount"] = candidates
    if thoughts:
        counted["thoughtsTokenCount"] = thoughts
    counted["totalTokenCount"] = usage.input_tokens + candidates + thoughts
    if usage.image_tokens:
        counted["promptTokensDetails"] = [
            {"modality": "TEXT", "tokenCount": usage.input_tokens - usage.image_tokens},
            {"modality": "IMAGE", "tokenCount": usage.image_tokens},
        ]
    if image_output:
        counted["candidatesTokensDetails"] = [{"modality": "IMAGE", "tokenCount": candidates}]
    return counted


def _blocked_usage(usage: Usage) -> dict[str, Any]:
    """The usage of a blocked prompt: the prompt was counted, and nothing was generated."""
    counted: dict[str, Any] = {"promptTokenCount": usage.input_tokens}
    if usage.cache_read_tokens:
        counted["cachedContentTokenCount"] = usage.cache_read_tokens
    counted["totalTokenCount"] = usage.input_tokens
    return counted


def picture_part() -> dict[str, Any]:
    """The mock's fixed picture, as a part carries it."""
    picture = samples.image("png")
    return {
        "inlineData": {
            "mimeType": picture.content_type,
            "data": base64.b64encode(picture.data).decode(),
        }
    }


def _call_part(block: ToolCallBlock) -> dict[str, Any]:
    call: dict[str, Any] = {"name": block.name, "args": block.arguments_object}
    if block.call_id is not None:
        # `FunctionCall.id` in the `google-genai` SDK (`types.py`); sent only when written.
        call["id"] = block.call_id
    return {"functionCall": call}


def _thought_part(
    block: ThinkingBlock, text: str, *, protocol: str, signed: bool = True
) -> dict[str, Any]:
    """A thought as a part: text marked as thought, signed by the model that thought it."""
    part: dict[str, Any] = {"text": text, "thought": True}
    if signed:
        part["thoughtSignature"] = sign(f"{protocol}:{block.id}")
    return part


def parts_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The candidate's parts: the reply's blocks, each in its own shape."""
    parts: list[dict[str, Any]] = []
    for block in plan.blocks:
        if isinstance(block, ThinkingBlock):
            parts.append(_thought_part(block, block.text, protocol=plan.request.protocol))
        elif isinstance(block, TextBlock):
            parts.append({"text": block.text})
        elif isinstance(block, ToolCallBlock):
            parts.append(_call_part(block))
        else:
            parts.append(picture_part())
    return parts


def _candidate(plan: ResponsePlan, parts: list[dict[str, Any]], *, index: bool) -> dict[str, Any]:
    """One candidate; a stream names its place in the list with `index`."""
    candidate: dict[str, Any] = {
        "content": {"parts": parts, "role": "model"},
        "finishReason": FINISH_REASONS[plan.stop],
    }
    if plan.stop is StopReason.CONTENT_FILTER:
        candidate["safetyRatings"] = [dict(item) for item in FILTERED]
    if index:
        candidate["index"] = 0
    return candidate


def _identity(plan: ResponsePlan, *, complete: bool) -> dict[str, Any]:
    """What an answer carries besides the candidate and the usage.

    A complete answer is identified by `responseId`, for a client to quote about one answer;
    the answers of a stream carry none.
    """
    body: dict[str, Any] = {"modelVersion": plan.request.model}
    if complete:
        body["responseId"] = plan.id
    return body


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A complete answer."""
    if prompt_was_blocked(plan):
        return {
            "promptFeedback": {
                "blockReason": "SAFETY",
                "safetyRatings": [dict(item) for item in FILTERED],
            },
            "usageMetadata": _blocked_usage(plan.usage),
        }
    return {
        "candidates": [_candidate(plan, parts_of(plan), index=False)],
        "usageMetadata": usage_of(plan.usage, image_output=carries_only_pictures(plan)),
        **_identity(plan, complete=True),
    }


def chunks_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The answers of a stream, in the order the API sends them.

    Text and thoughts arrive in parts of a few characters, a thought signed on its first;
    a function call and a picture arrive whole. The last answer carries no part, and with it
    the finish reason and the usage.
    """
    if prompt_was_blocked(plan):
        return [body_of(plan)]
    protocol = plan.request.protocol
    stream: list[dict[str, Any]] = []
    for block in plan.blocks:
        if isinstance(block, TextBlock):
            stream.extend(_chunk({"text": piece}) for piece in pieces(block.text))
        elif isinstance(block, ThinkingBlock):
            stream.extend(
                _chunk(_thought_part(block, piece, protocol=protocol, signed=number == 0))
                for number, piece in enumerate(pieces(block.text))
            )
        elif isinstance(block, ToolCallBlock):
            stream.append(_chunk(_call_part(block)))
        else:
            stream.append(_chunk(picture_part()))
    stream.append(
        {
            "candidates": [_candidate(plan, [], index=True)],
            "usageMetadata": usage_of(plan.usage, image_output=carries_only_pictures(plan)),
            **_identity(plan, complete=False),
        }
    )
    return stream


def _chunk(part: dict[str, Any]) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [part], "role": "model"}, "index": 0}]}


def error_chunk(kind: ErrorKind) -> dict[str, Any]:
    """The error a stream turns into once it has started: an `error` object in place of a
    chunk."""
    return http.error_body(kind)


def count_tokens_body(plan: ResponsePlan) -> dict[str, Any]:
    """What `countTokens` answers: the whole prompt, the part a cache served included."""
    counted: dict[str, Any] = {"totalTokens": plan.usage.input_tokens}
    if plan.usage.cache_read_tokens:
        counted["cachedContentTokenCount"] = plan.usage.cache_read_tokens
    return counted
