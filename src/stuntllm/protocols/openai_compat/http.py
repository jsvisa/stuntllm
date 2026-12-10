"""The headers of an OpenAI-shaped response."""

from __future__ import annotations

from collections.abc import Sequence

from stuntllm.transports import sse

RATE_LIMIT_HEADERS: tuple[tuple[str, str], ...] = (
    ("x-ratelimit-limit-requests", "5000"),
    ("x-ratelimit-limit-tokens", "2000000"),
    ("x-ratelimit-remaining-requests", "4999"),
    ("x-ratelimit-remaining-tokens", "1999990"),
    ("x-ratelimit-reset-requests", "1ms"),
    ("x-ratelimit-reset-tokens", "6m0s"),
)

PROCESSING_MS = "5"


def response_headers(request_id: str) -> list[tuple[str, str]]:
    """The headers an OpenAI response carries: its id, how long it took, and its rate limits."""
    return [
        ("x-request-id", request_id),
        ("openai-processing-ms", PROCESSING_MS),
        *RATE_LIMIT_HEADERS,
    ]


def stream_headers(request_id: str) -> tuple[tuple[str, str], ...]:
    """The headers of a stream: those of a response, behind the stream's own."""
    return (
        ("content-type", sse.CONTENT_TYPE),
        *sse.STREAM_HEADERS,
        *response_headers(request_id),
    )


def rate_limited(headers: Sequence[tuple[str, str]], retry_after: int) -> list[tuple[str, str]]:
    """The same headers on a 429: nothing is left, and the client is told how long to wait."""
    limited = [
        (name, "0" if name.startswith("x-ratelimit-remaining") else value)
        for name, value in headers
    ]
    limited.append(("retry-after", str(retry_after)))
    return limited
