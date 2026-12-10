"""Server-sent events, the text framing Anthropic and OpenAI stream their events in.

A frame is one or more ``field: value`` lines and a blank line. Anthropic names its events
(``event: message_start``); OpenAI sends ``data:`` lines only. The data is one JSON document on
one line: JSON escapes its newlines, so it never needs a second ``data:`` line.
"""

from __future__ import annotations

from collections.abc import Sequence

from stuntllm.core import jsonio

CONTENT_TYPE = "text/event-stream; charset=utf-8"
STREAM_HEADERS: tuple[tuple[str, str], ...] = (
    ("cache-control", "no-cache"),
    ("connection", "keep-alive"),
    ("x-accel-buffering", "no"),
)
"""The headers of a stream, after its `content-type`."""

DONE = b"data: [DONE]\n\n"
"""The line OpenAI's Chat Completions stream ends with."""


def frame(data: object, event: str | None = None) -> bytes:
    """One frame carrying `data` as JSON, preceded by an `event:` line when it has a name."""
    lines = [] if event is None else [f"event: {event}"]
    lines.append(f"data: {jsonio.dumps(data)}")
    return ("\n".join(lines) + "\n\n").encode()


def named(event: str, data: object) -> bytes:
    """A frame whose event carries its name, as Anthropic sends them."""
    return frame(data, event)


def stream_bytes(frames: Sequence[bytes]) -> bytes:
    """The frames of a stream joined, as one reader would see them arrive."""
    return b"".join(frames)
