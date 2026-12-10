"""Small helpers the codec tests share."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

UNSET = object()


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


def plan_from(
    codec: Any,
    body: dict[str, Any] | None,
    directive: dict[str, Any] | None = None,
    *,
    path: str | None = None,
    failure: Any = UNSET,
) -> Any:
    """Parse `body` with `codec` and build the plan for `directive`, as the server would."""
    from stuntllm.core.directives import Channel, Resolved, parse_directive
    from stuntllm.core.plan import build_plan
    from stuntllm.protocols.base import IncomingRequest

    routes = codec.routes()
    route = routes[0] if path is None else next(r for r in routes if r.path == path)
    incoming = IncomingRequest(
        "POST", route.path, route.operation, {}, (), (), json.dumps(body or {}).encode()
    )
    description = codec.parse(incoming)
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY if directive else None)
    options = {} if failure is UNSET else {"failure": failure}
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
        **options,
    )
