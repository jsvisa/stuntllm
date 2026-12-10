"""Errors and faults: the ways an answer can fail.

An *error* is an HTTP response in the provider's own format. Every codec gives the same
`ErrorKind` its own status, body and headers. A *fault* is what happens to the connection or
the stream instead of a complete answer: it is late, cut, replaced by the provider's in-stream
error, never sent, or reset.

`FaultBook` keeps the `fail_times` budget.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field

from stuntllm.core import models


class ErrorKind(StrEnum):
    """An error answer, by meaning rather than by one vendor's word for it."""

    INVALID_REQUEST = "invalid_request"
    """400: the request is malformed."""
    CONTEXT_TOO_LONG = "context_too_long"
    """400: the prompt exceeds the model's context window."""
    RATE_LIMIT = "rate_limit"
    """429, with a `retry-after` header."""
    SERVER_ERROR = "server_error"
    """500, or another 5xx the test names."""
    OVERLOADED = "overloaded"
    """The provider has more work than it can take."""
    CONTENT_FILTER = "content_filter"
    """The answer was filtered: a 200 whose stop reason says so, not an HTTP error."""


class FaultKind(StrEnum):
    """A connection-level fault."""

    SLOW = "slow"
    """Slow first byte: wait, then answer normally."""
    CUT = "cut"
    """A stream that stops after a few events, a body that stops mid-way."""
    MIDSTREAM = "midstream"
    """A stream that turns into the provider's in-stream error after a few events."""
    HANG = "hang"
    """No answer; the connection closes once the delay has passed."""
    RESET = "reset"
    """The connection is reset before anything is answered."""


class Failure(BaseModel):
    """What the `fault` key asks for."""

    model_config = models.STRICT

    kind: ErrorKind | FaultKind
    status: int | None = None
    """The HTTP status the test named, when it named a number."""

    @property
    def spelling(self) -> str:
        """The `fault` value as the test wrote it."""
        return str(self.status) if self.status is not None else str(self.kind)


class Fault(BaseModel):
    """The fault a plan carries once its delay is resolved."""

    model_config = models.STRICT

    kind: FaultKind
    delay_ms: int = Field(default=0, ge=0)


DEFAULT_DELAY_MS: dict[FaultKind, int] = {
    FaultKind.SLOW: 1000,
    FaultKind.HANG: 30_000,
    FaultKind.CUT: 0,
    FaultKind.MIDSTREAM: 0,
    FaultKind.RESET: 0,
}
"""`delay_ms` when the directive does not set it."""


def _fault_values() -> str:
    errors = [kind.value for kind in ErrorKind]
    faults = [kind.value for kind in FaultKind]
    return ", ".join([*errors, *faults, "400", "429", "500-599"])


def parse_failure(value: object) -> Failure | None:
    """The `fault` value as a `Failure`, or None when there is none.

    Errors may be named by kind or by status: `429` is `rate_limit`, `529` is `overloaded`,
    and any other 5xx is `server_error` at that status.
    """
    if value is None:
        return None
    if isinstance(value, Failure):
        return value
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"fault must be one of {_fault_values()}")
    text = str(value).strip().lower()
    try:
        return Failure(kind=FaultKind(text))
    except ValueError:
        pass
    try:
        return Failure(kind=ErrorKind(text))
    except ValueError:
        pass
    if text.isdigit():
        status = int(text)
        by_status = {400: ErrorKind.INVALID_REQUEST, 429: ErrorKind.RATE_LIMIT}
        if status in by_status:
            return Failure(kind=by_status[status], status=status)
        if status == 529:
            return Failure(kind=ErrorKind.OVERLOADED, status=status)
        if 500 <= status <= 599:
            return Failure(kind=ErrorKind.SERVER_ERROR, status=status)
    raise ValueError(f"fault must be one of {_fault_values()}")


class FaultBook:
    """How many faults each tag has spent, for `fail_times`."""

    def __init__(self) -> None:
        self._spent: dict[str, int] = {}
        self._lock = threading.Lock()

    def should_fail(
        self,
        failure: Failure | None,
        *,
        label: str,
        fail_on: Sequence[str] = (),
        fail_times: int = 0,
        tag: str = "",
    ) -> Failure | None:
        """The failure this request gets: the directive's, unless its scope or budget spares it.

        `fail_on` limits the failure to requests whose label is listed. `fail_times` limits it
        to the first so many requests that share the directive's tag, so a retry can succeed.
        A request outside `fail_on` neither fails nor spends one.
        """
        if failure is None or (fail_on and label not in fail_on):
            return None
        if fail_times == 0:
            return failure
        with self._lock:
            spent = self._spent.get(tag, 0)
            if spent >= fail_times:
                return None
            self._spent[tag] = spent + 1
        return failure

    def reset(self) -> None:
        with self._lock:
            self._spent.clear()


def cut_point(count: int) -> int:
    """How many of `count` frames or events a cut answer still delivers."""
    return max(2, count // 2)
