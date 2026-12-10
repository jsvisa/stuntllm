"""Small helpers the codec tests share."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any


async def collect(frames: AsyncIterator[bytes]) -> list[bytes]:
    return [frame async for frame in frames]


def parse_sse(frames: list[bytes]) -> list[tuple[str | None, Any]]:
    """`(event, data)` of the frames of a stream, in order."""
    events: list[tuple[str | None, Any]] = []
    for frame in frames:
        event: str | None = None
        data: list[str] = []
        for line in frame.decode().splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        if data:
            joined = "\n".join(data)
            events.append((event, json.loads(joined) if joined != "[DONE]" else "[DONE]"))
    return events


def counter(start: int = 1) -> Any:
    """A token source whose tokens are countable: 32 hex digits of a number."""
    state = [start - 1]

    def token() -> str:
        state[0] += 1
        return f"{state[0]:032x}"

    return token
