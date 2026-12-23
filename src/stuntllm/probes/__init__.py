"""Probes: a request, what must hold of its answer, and what is only noted.

The mock's shape tests and a check of a server that claims a protocol share this account of an
answer: `shapes` compares one with a sample, `corpus` reads the samples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Level(StrEnum):
    """What a probe says about a server, from the least to the most it can get right."""

    REACHABLE = "reachable"
    SHAPE = "shape"
    STREAM = "stream"
    TOOL_CALLS = "tool_calls"
    ERRORS = "errors"
    USAGE = "usage"


@dataclass(frozen=True)
class Answer:
    """What a server answered: a body, or the events of a stream as `(event, data)`."""

    status: int
    headers: Mapping[str, str]
    body: Any = None
    events: tuple[tuple[str | None, Any], ...] = ()


@dataclass(frozen=True)
class Expectation:
    """Something an answer should do, in words, and whether one does it."""

    says: str
    holds: Callable[[Answer], bool]


@dataclass(frozen=True)
class Probe:
    """One request of one protocol.

    A server takes no directive, so a probe asks for a kind of answer in the request itself and
    checks the shape, never the words. `directive` is what makes the mock answer that kind.

    `route` is the path as the mock serves it and `request` the body without its `model`. The
    name is that of the documented sample the probe asks for, where there is one, so that an
    answer saved under it replaces that sample.
    """

    name: str
    protocol: str
    level: Level
    route: str
    request: Mapping[str, Any]
    must: tuple[Expectation, ...]
    notes: tuple[Expectation, ...] = ()
    directive: Mapping[str, Any] = field(default_factory=dict)
    refused_by_vendor: bool = False
    """The vendor refuses this request, so a server that takes it is `looser`."""
    wrong_key: bool = False
    """Sent with a key that is not the server's; the vendor refuses it."""
    method: str = "POST"
    """A `GET` has no body and no `model` in one; `{model}` in its route is the checked one."""
    optional: bool = False
    """A feature a server may not have: refusing the request reads as `unsupported`."""
