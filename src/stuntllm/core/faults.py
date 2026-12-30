"""Errors and faults: the ways an answer can fail.

An *error* is an HTTP response in the provider's own format. Every codec gives the same
`ErrorKind` its own status, body and headers. A *fault* is what happens to the connection or
the stream instead of a complete answer: it is late, cut, replaced by the provider's in-stream
error, truncated behind an orderly end, never sent, or reset.

`answer()` sends one plan over a connection, at the pace the directive asks for (`ttft_ms`,
`chunk_ms`), and applies the plan's fault on the way. It knows no protocol (the encoder belongs
to the codec) and no server (the connection is implemented for ASGI in `server.py`). A
subscription's limit (`usage_limit`, `usage_not_included`) is an error too, answered by the
codec's `limit_error` where the protocol has a way to say it.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, Field

from stuntllm.core import models
from stuntllm.core.rate_limits import RateLimitHeader, applied, usage_values

if TYPE_CHECKING:
    from stuntllm.core.plan import ResponsePlan
    from stuntllm.core.response import Encoder, Response


class ErrorKind(StrEnum):
    """An error answer, by meaning rather than by one vendor's word for it."""

    INVALID_REQUEST = "invalid_request"
    """400: the request is malformed."""
    UNAUTHORIZED = "unauthorized"
    """401 or 403: the request's credentials are missing or not acceptable."""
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
    USAGE_LIMIT = "usage_limit"
    """429: a subscription's usage limit is used up for its window, as Claude Code and Codex
    are told by the plan they are signed in to."""
    USAGE_NOT_INCLUDED = "usage_not_included"
    """429: the subscription does not include the model, as ChatGPT's backend tells Codex."""


SUBSCRIPTION_LIMITS: Final[frozenset[ErrorKind]] = frozenset(
    {ErrorKind.USAGE_LIMIT, ErrorKind.USAGE_NOT_INCLUDED}
)
"""The errors a subscription's limit sends. A protocol answers them in its own way only where it
can say so (`Codec.answers`); anywhere else they are a plain rate limit, and `build_plan` makes
that change before the plan is built."""


class FaultKind(StrEnum):
    """A connection-level fault."""

    SLOW = "slow"
    """Slow first byte: wait, then answer normally."""
    CUT = "cut"
    """A stream that stops after a few events, a body that stops mid-way."""
    TRUNCATE = "truncate"
    """What `cut` delivers, in a response that ends normally: nothing on the wire says that
    the rest is missing."""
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
    FaultKind.TRUNCATE: 0,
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


class Connection(Protocol):
    """What `answer()` needs from a connection."""

    async def start(self, status: int, headers: Sequence[tuple[str, str]]) -> None: ...
    async def write(self, data: bytes) -> None: ...
    async def flush(self) -> None:
        """Send now whatever `write` has kept back."""

    async def finish(self) -> None: ...
    async def drop(self) -> None: ...
    async def reset(self) -> None: ...


async def answer(
    plan: ResponsePlan,
    encoder: Encoder,
    connection: Connection,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    limit_headers: Sequence[RateLimitHeader] = (),
    usage_headers: Sequence[RateLimitHeader] = (),
    paced: bool = True,
    failed: Callable[[ResponsePlan, int | None], Response] | None = None,
) -> int:
    """Send one answer over the connection, applying the plan's fault.

    Returns the status the client was given, or 0 when the connection went away first.
    `sleep` is what waits for a delay; a test may replace it, and a server may raise from it to
    give the answer up, as when the client has gone.

    The directive's `ttft_ms` is waited before the first byte of an answer, after the delay of a
    `slow` fault, and its `chunk_ms` between two events of a stream. An HTTP error is not an
    answer and waits for neither. `paced` False ignores both, for a transport without them.

    `limit_headers` names the encoder's rate-limit response headers; one of them carries the
    value the test set in the directive's `rate_limits`, on an error as on an answer.
    `usage_headers` names the provider's subscription-usage headers; one of them is added, on
    an error as on an answer, only when the test set its value in `rate_limits`.
    `failed` makes a plan's error answer, given the plan and the `retry-after` seconds, for a
    codec whose error format depends on the request; without it `encoder.error` does.
    """
    fault = plan.fault
    if fault is not None:
        if fault.kind is FaultKind.RESET:
            await connection.reset()
            return 0
        if fault.kind is FaultKind.HANG:
            await sleep(fault.delay_ms / 1000)
            await connection.drop()
            return 0
        if fault.kind is FaultKind.SLOW:
            await sleep(fault.delay_ms / 1000)
    ttft_ms = plan.directive.ttft_ms if paced else 0
    chunk_ms = plan.directive.chunk_ms if paced else 0
    if ttft_ms and plan.error is None:
        await sleep(ttft_ms / 1000)
    if plan.error is not None:
        if plan.error in SUBSCRIPTION_LIMITS:
            # The codec's own answer: it names the window that is used up, and sends no
            # `retry-after`, because waiting a second is not what clears a plan's limit.
            response = encoder.limit_error(plan)
        else:
            retry_after = plan.directive.retry_after if plan.error is ErrorKind.RATE_LIMIT else None
            if failed is None:
                response = encoder.error(
                    plan.error, plan.error_message, plan.error_status, retry_after
                )
            else:
                response = failed(plan, retry_after)
        await connection.start(
            response.status, _headers(response, plan, limit_headers, usage_headers)
        )
        await connection.write(response.body)
        await connection.finish()
        return response.status
    if not plan.request.stream:
        response = encoder.encode(plan)
        if fault is not None and fault.kind is FaultKind.TRUNCATE:
            # Before the headers are made: the length declared is that of the half sent.
            half = response.body[: len(response.body) // 2]
            response = response.model_copy(update={"body": half})
        # The declared length is the whole body, so a cut leaves the client short of it.
        await connection.start(
            response.status, _headers(response, plan, limit_headers, usage_headers)
        )
        if fault is not None and fault.kind is FaultKind.CUT:
            await connection.write(response.body[: len(response.body) // 2])
            await connection.drop()
        else:
            await connection.write(response.body)
            await connection.finish()
        return response.status
    events = [event async for event in encoder.stream(plan)]
    kind = fault.kind if fault is not None else None
    if kind in (FaultKind.CUT, FaultKind.TRUNCATE):
        events = events[: cut_point(len(events))]
    elif kind is FaultKind.MIDSTREAM:
        kept = events[: cut_point(len(events))]
        error_event = encoder.stream_error(plan, ErrorKind.OVERLOADED, len(kept))
        events = [*kept, error_event]
    await connection.start(
        200, limited(encoder.stream_headers(plan), plan, limit_headers, usage_headers)
    )
    if chunk_ms:
        for at, event in enumerate(events):
            if at:
                # The connection keeps the last write back; it has to leave before the wait.
                await connection.flush()
                await sleep(chunk_ms / 1000)
            await connection.write(event)
    else:
        for event in events:
            await connection.write(event)
    if kind is FaultKind.CUT:
        await connection.drop()
    else:
        await connection.finish()
    return 200


def _headers(
    response: Response,
    plan: ResponsePlan,
    limit_headers: Sequence[RateLimitHeader],
    usage_headers: Sequence[RateLimitHeader] = (),
) -> Sequence[tuple[str, str]]:
    return (
        *limited(response.headers, plan, limit_headers, usage_headers),
        ("content-length", str(len(response.body))),
    )


def limited(
    headers: Sequence[tuple[str, str]],
    plan: ResponsePlan,
    limit_headers: Sequence[RateLimitHeader],
    usage_headers: Sequence[RateLimitHeader] = (),
) -> Sequence[tuple[str, str]]:
    """The headers with the rate-limit values the test set, when it set any.

    The provider's own headers are replaced in place; a usage header is added, at the end, only
    when the test set its value.
    """
    if not plan.rate_limits:
        return headers
    sent = tuple(headers)
    if limit_headers:
        sent = applied(sent, plan.rate_limits, limit_headers)
    return (*sent, *usage_values(plan.rate_limits, usage_headers))
