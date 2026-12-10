"""Running a codec's sample of a socket conversation against the mock: open, send, read.

A sample here is one WebSocket and a list of steps. The first step sends nothing: it is answered
by the handshake. Each step after it sends what its request names, one client event, and checks
the events it is answered, in order, the way `steps` checks an HTTP answer. A step may say that
the server closes the socket instead (`close`): what arrived before the close is checked the
same way, and there must be nothing more.

The sample's `connect` says how the socket is opened: its `path`, its query `params` and its
`headers`.

At the end of a sample no event may be left over: one the mock sent beyond what the last step
names would be read by whoever comes next, so the runner waits a moment to be sure.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as socket_connect

from stuntllm.tests import samples
from stuntllm.tests.steps import assert_exact

TIMEOUT = 5.0
"""Seconds a step waits for one event before it fails instead of hanging."""

QUIET = 0.2
"""Seconds the end of a sample waits for an event that should not come."""

Check = Callable[[Mapping[str, Any]], list[str]]
"""What a test adds to the shape check of each event: its problems, or none."""


def names(package: Path, document: str) -> list[str]:
    return [sample["name"] for sample in samples.load(package, document)["samples"]]


def run(
    server_url: str,
    package: Path,
    document: str,
    name: str,
    *,
    path: str,
    check: Check | None = None,
) -> None:
    """Open one socket for the sample, with the directives its connect names, and check what
    each step is answered."""
    source = samples.load(package, document)["source"]
    assert source["kind"] == "documentation", source
    assert source["pinned"] is False, source
    sample = next(
        item for item in samples.load(package, document)["samples"] if item["name"] == name
    )
    opening = sample.get("connect", {})
    address = urlsplit(server_url)
    url = f"ws://{address.hostname}:{address.port}{opening.get('path', path)}"
    params = opening.get("params")
    if params:
        url = f"{url}?{urlencode(params)}"
    with socket_connect(url, proxy=None, additional_headers=opening.get("headers")) as socket:
        closed = False
        for step in sample["steps"]:
            closed = _step(socket, step, check)
        if not closed:
            _quiet(socket)


def _step(socket: ClientConnection, step: dict[str, Any], check: Check | None) -> bool:
    """Send one step's event and check what it is answered. Says whether the server closed
    the socket."""
    request = step.get("request", {})
    if "event" in request:
        socket.send(json.dumps(request["event"]))
    elif "text" in request:
        socket.send(request["text"])
    elif "bytes" in request:
        socket.send(bytes(request["bytes"]))
    expected = step.get("response")
    if expected is None:
        return False
    shapes = expected.get("events", [])
    if expected.get("close"):
        seen = _drain(socket)
        arrived = [event.get("type") for event in seen]
        assert len(seen) == len(shapes), (
            f"{len(seen)} events came before the close, expected {len(shapes)}: {arrived}"
        )
    else:
        seen = [_event(socket.recv(timeout=TIMEOUT)) for _ in shapes]
    for event, shape in zip(seen, shapes, strict=True):
        where = f"event {shape.get('type')}"
        samples.assert_shape(event, shape, where)
        assert_exact(event, shape, where)
        problems = check(event) if check is not None else []
        assert problems == [], f"{where}: {problems}"
    return bool(expected.get("close"))


def _drain(socket: ClientConnection) -> list[dict[str, Any]]:
    """Every event until the server closes the socket, which it must."""
    seen: list[dict[str, Any]] = []
    try:
        while True:
            seen.append(_event(socket.recv(timeout=TIMEOUT)))
    except ConnectionClosed:
        return seen


def _event(message: str | bytes) -> dict[str, Any]:
    if isinstance(message, bytes):
        raise AssertionError(f"a binary message came where an event was expected: {message[:80]!r}")
    value = json.loads(message)
    assert isinstance(value, dict), f"an event was expected, got {message[:200]!r}"
    return value


def _quiet(socket: ClientConnection) -> None:
    """No event is left over after the last step."""
    try:
        extra = socket.recv(timeout=QUIET)
    except TimeoutError:
        return
    raise AssertionError(f"an event is left over after the last step: {str(extra)[:200]}")
