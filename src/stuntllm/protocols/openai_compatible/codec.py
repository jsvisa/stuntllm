"""OpenAI-compatible providers: Chat Completions under a provider's path prefix.

`/deepseek/chat/completions` and `/deepseek/v1/chat/completions` are OpenAI's Chat Completions
with DeepSeek's differences. The bodies are `openai_compat`'s; what is the provider's own is
its profile (`profiles.py`), and the path's first segment selects it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compatible.profiles import PROFILES, Profile, profile_named
from stuntllm.transports import sse


class OpenAICompatibleCodec(Codec):
    """Chat Completions as the OpenAI-compatible providers speak it, one path prefix each."""

    name: ClassVar[str] = "openai_compatible"

    def __init__(self, profiles: tuple[Profile, ...] = PROFILES) -> None:
        self.profiles = profiles

    @property
    def rate_limit_headers(self) -> tuple[RateLimitHeader, ...]:  # type: ignore[override]
        return tuple(header for profile in self.profiles for header in profile.rate_limit_headers)

    def routes(self) -> tuple[Route, ...]:
        return tuple(
            Route("POST", f"/{profile.name}/{path}", f"{profile.name}/chat")
            for profile in self.profiles
            for path in profile.paths
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        profile = self._profile(request.operation)
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        # The operation keeps the provider's name: the answer needs it to find the profile.
        return profile.describe(self.name, request.operation, body)

    def encode(self, plan: ResponsePlan) -> Response:
        profile = self._profile(plan.request.operation)
        return json_response(profile.completion_of(plan), profile.response_headers(plan.id))

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        profile = self._profile(plan.request.operation)
        for chunk in profile.chunks_of(plan):
            yield sse.frame(chunk)
        yield sse.DONE

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return self._profile(plan.request.operation).stream_headers(plan.id)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return sse.frame(self._error_body(self._profile(plan.request.operation), kind))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        # An error is answered before the request is parsed, so the provider is not known
        # yet: the first profile's format stands in, since they share OpenAI's shape.
        profile = self.profiles[0]
        headers = profile.response_headers(token_hex())
        if kind is ErrorKind.RATE_LIMIT:
            headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
        if kind is ErrorKind.OVERLOADED:
            status = None
        return json_response(
            self._error_body(profile, kind, message),
            headers,
            status if status is not None else profile.errors[kind][0],
        )

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        """The answer of the provider the request named, which the operation keeps: each
        provider words it its own way."""
        try:
            profile = self._profile(request.operation)
        except LookupError:
            profile = self.profiles[0]
        text = profile.missing_model or f"The model '{model}' does not exist"
        return json_response(
            self._error_body(profile, ErrorKind.INVALID_REQUEST, text),
            profile.response_headers(token_hex()),
            profile.errors[ErrorKind.INVALID_REQUEST][0],
        )

    def _profile(self, operation: str) -> Profile:
        found = profile_named(operation.partition("/")[0])
        if found is None or found not in self.profiles:
            raise LookupError(f"no OpenAI-compatible provider is named {operation!r}")
        return found

    def _error_body(
        self, profile: Profile, kind: ErrorKind, message: str | None = None
    ) -> dict[str, Any]:
        _, type_, code, param = profile.errors[kind]
        return {
            "error": {
                "message": message or profile.messages.get(kind) or kind.value,
                "type": type_,
                "param": param,
                "code": code,
            }
        }
