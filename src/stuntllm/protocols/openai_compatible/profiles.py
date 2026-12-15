"""The profiles of OpenAI-compatible providers: what each does differently from OpenAI.

A provider that speaks Chat Completions has OpenAI's shape with a few differences, and the
ones that matter to a gateway are the usage fields and the errors. So a provider is a
*profile*: the facts below, and nothing else. The codec reads and writes OpenAI's bodies
through `openai_compat`, then applies the profile of the provider its path names. Another
provider is another entry.

DeepSeek is the one profile here:

- the reply's reasoning is a `reasoning_content` field, on the message and on each delta;
- a model reasons when it is `deepseek-reasoner`, or when the request's `thinking` has its
  type `enabled`;
- the usage says what the prompt cache hit and what it missed, in `prompt_cache_hit_tokens`
  and `prompt_cache_miss_tokens`, whose sum is `prompt_tokens`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import (
    ReasoningRequest,
    RequestDescription,
    ResponsePlan,
    ThinkingBlock,
    pieces,
)
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.protocols.openai_compat import chat
from stuntllm.protocols.openai_compat.errors import Table
from stuntllm.protocols.openai_compat.http import response_headers, stream_headers
from stuntllm.protocols.openai_compat.request import chat_description


@dataclass(frozen=True)
class Profile:
    """What an OpenAI-compatible provider does differently from OpenAI."""

    name: str
    """The path segment that selects the provider."""
    paths: tuple[str, ...]
    """What follows that segment: the provider's own paths to Chat Completions."""
    default_model: str
    reasoning_models: tuple[str, ...]
    """Models that reason whether or not the request asks for it."""
    thinking_key: str | None
    """The request field that turns reasoning on, as `{"type": "enabled"}`; None when none."""
    cache_fields: tuple[str, str] | None
    """The usage fields that say what the prompt cache hit and missed; None when there are none."""
    errors: Table
    messages: dict[ErrorKind, str]
    rate_limit_headers: tuple[RateLimitHeader, ...] = ()
    """The provider's rate-limit response headers; empty when it reports none."""
    missing_model: str = ""
    """What the provider answers a model it does not serve, when its answer is not OpenAI's
    404: DeepSeek's is a 400 `Model Not Exist`."""

    def reasoning_on(self, body: Mapping[str, Any]) -> bool:
        """Whether a request has the model reason."""
        if body.get("model") in self.reasoning_models:
            return True
        thinking = body.get(self.thinking_key) if self.thinking_key else None
        return isinstance(thinking, Mapping) and thinking.get("type") == "enabled"

    def describe(
        self, protocol: str, operation: str, body: Mapping[str, Any]
    ) -> RequestDescription:
        """The request as Chat Completions reads it, with the provider's idea of reasoning."""
        described = chat_description(protocol, operation, body)
        model = described.model or self.default_model
        return described.model_copy(
            update={"model": model, "reasoning": ReasoningRequest(enabled=self.reasoning_on(body))}
        )

    def completion_of(self, plan: ResponsePlan) -> dict[str, Any]:
        """OpenAI's completion, with the provider's usage and its reasoning text."""
        body = chat.completion(plan)
        body["usage"] = self.usage_of(plan)
        body["choices"] = [_with_reasoning(choice, plan) for choice in body["choices"]]
        return body

    def chunks_of(self, plan: ResponsePlan) -> list[dict[str, Any]]:
        """OpenAI's chunks, with the provider's usage and its reasoning deltas first."""
        sent: list[dict[str, Any]] = []
        for chunk in chat.chunks(plan):
            if "usage" in chunk:
                chunk = {**chunk, "usage": self.usage_of(plan)}
            sent.append(chunk)
            # After the opening chunk, and before any content: the reasoning, in its own deltas.
            if chunk["choices"] and "role" in chunk["choices"][0]["delta"]:
                sent.extend(_reasoning_chunks(chunk, plan))
        return sent

    def usage_of(self, plan: ResponsePlan) -> dict[str, Any]:
        """Chat Completions' usage, and what the prompt cache hit and missed when it says."""
        counted = chat.usage_of(plan.usage)
        if self.cache_fields is None:
            return counted
        hit, miss = self.cache_fields
        cached = counted["prompt_tokens_details"]["cached_tokens"]
        usage: dict[str, Any] = {
            "prompt_tokens": counted["prompt_tokens"],
            "completion_tokens": counted["completion_tokens"],
            "total_tokens": counted["total_tokens"],
            hit: cached,
            miss: max(0, counted["prompt_tokens"] - cached),
        }
        usage.update(
            {
                key: value
                for key, value in counted.items()
                if key not in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
        )
        return usage

    def response_headers(self, request_id: str) -> list[tuple[str, str]]:
        if not self.rate_limit_headers:
            return [("x-request-id", request_id)]
        return response_headers(request_id)

    def stream_headers(self, request_id: str) -> tuple[tuple[str, str], ...]:
        if not self.rate_limit_headers:
            return (
                ("content-type", "text/event-stream; charset=utf-8"),
                ("cache-control", "no-cache"),
                ("connection", "keep-alive"),
                ("x-accel-buffering", "no"),
                ("x-request-id", request_id),
            )
        return stream_headers(request_id)


def _thinking_of(plan: ResponsePlan) -> str:
    if not plan.request.reasoning.enabled:
        return ""
    return "".join(block.text for block in plan.blocks if isinstance(block, ThinkingBlock))


def _with_reasoning(choice: dict[str, Any], plan: ResponsePlan) -> dict[str, Any]:
    thinking = _thinking_of(plan)
    if not thinking:
        return choice
    return {**choice, "message": {**choice["message"], "reasoning_content": thinking}}


def _reasoning_chunks(chunk: dict[str, Any], plan: ResponsePlan) -> list[dict[str, Any]]:
    """The reply's reasoning as deltas, in chunks shaped like the one they follow."""
    base = {key: value for key, value in chunk.items() if key != "choices"}
    return [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": piece},
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
        }
        for piece in pieces(_thinking_of(plan))
    ]


DEEPSEEK: Final[Profile] = Profile(
    name="deepseek",
    paths=("chat/completions", "v1/chat/completions"),
    default_model="deepseek-chat",
    reasoning_models=("deepseek-reasoner",),
    thinking_key="thinking",
    cache_fields=("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"),
    errors={
        ErrorKind.INVALID_REQUEST: (400, "invalid_request_error", "invalid_request_error", None),
        ErrorKind.UNAUTHORIZED: (401, "authentication_error", "invalid_request_error", None),
        ErrorKind.CONTEXT_TOO_LONG: (
            400,
            "invalid_request_error",
            "invalid_request_error",
            None,
        ),
        ErrorKind.RATE_LIMIT: (429, "rate_limit_error", "rate_limit_exceeded", None),
        ErrorKind.SERVER_ERROR: (500, "server_error", "server_error", None),
        ErrorKind.OVERLOADED: (503, "server_error", "server_error", None),
    },
    messages={
        ErrorKind.INVALID_REQUEST: "Invalid request.",
        ErrorKind.UNAUTHORIZED: "Authentication Fails, Your api key is invalid",
        ErrorKind.CONTEXT_TOO_LONG: (
            "This model's maximum context length is 131072 tokens. However, you requested 215000 "
            "tokens in the messages. Please reduce the length of the messages."
        ),
        ErrorKind.RATE_LIMIT: "The request has been rejected due to rate limiting.",
        ErrorKind.SERVER_ERROR: "The server had an error while processing your request.",
        ErrorKind.OVERLOADED: "The server is busy. Please try again later.",
    },
    missing_model="Model Not Exist",
)

PROFILES: Final[tuple[Profile, ...]] = (DEEPSEEK,)


def profile_named(name: str) -> Profile | None:
    return next((profile for profile in PROFILES if profile.name == name), None)
