"""The codec interface: the one contract every protocol implements.

A codec is one protocol. Its `parse` reads a request into a `RequestDescription`, which is all
`core` may know about the request. Its other methods are the `Encoder` half: they turn a
`ResponsePlan` into the protocol's wire format. A codec imports `core` and `transports`, never
another codec; what several protocols share lives in a library module (see `openai_compat`).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response


@dataclass(frozen=True)
class Route:
    """One path a codec serves. A `{name}` segment is a parameter, captured by name."""

    method: str
    path: str
    operation: str
    """What the route does, such as `messages`; the codec tells its methods apart by it."""

    def __post_init__(self) -> None:
        if not self.path.startswith("/"):
            raise ValueError(f"a route path starts with a slash: {self.path}")

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(segment for segment in self.path.split("/") if segment)

    @property
    def parameters(self) -> int:
        return sum(1 for segment in self.segments if _is_parameter(segment))

    def matches(self, segments: Sequence[str]) -> dict[str, str] | None:
        """The path parameters when `segments` is this route, else None."""
        pattern = self.segments
        if len(pattern) != len(segments):
            return None
        params: dict[str, str] = {}
        for expected, actual in zip(pattern, segments, strict=True):
            if _is_parameter(expected):
                params[expected[1:-1]] = actual
            elif expected != actual:
                return None
        return params


def _is_parameter(segment: str) -> bool:
    return segment.startswith("{") and segment.endswith("}")


@dataclass(frozen=True)
class IncomingRequest:
    """One request as the server hands it to the codec: its route is matched, its body read."""

    method: str
    path: str
    operation: str
    """What the matched route does."""
    params: dict[str, str]
    query: tuple[tuple[str, str], ...]
    headers: tuple[tuple[str, str], ...]
    """Header names and values, the names lower-cased."""
    body: bytes

    @property
    def json(self) -> dict[str, Any] | None:
        """The body as a JSON object, or None when it is empty or not a JSON object."""
        return jsonio.object_of(self.body)

    def header(self, name: str) -> str | None:
        for key, value in self.headers:
            if key == name.lower():
                return value
        return None


ERROR_STATUS: dict[ErrorKind, int] = {
    ErrorKind.INVALID_REQUEST: 400,
    ErrorKind.UNAUTHORIZED: 401,
    ErrorKind.CONTEXT_TOO_LONG: 400,
    ErrorKind.RATE_LIMIT: 429,
    ErrorKind.SERVER_ERROR: 500,
    ErrorKind.OVERLOADED: 503,
    ErrorKind.CONTENT_FILTER: 200,
}
"""The status an error kind usually has; a codec overrides where its provider differs."""


class RefusedError(Exception):
    """The codec refuses the request: `kind` is the error to answer, `message` its text."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class Codec:
    """Base class of every codec. Subclasses set `name` and implement every method."""

    name: ClassVar[str] = ""
    """The protocol's name, as the request log records it."""

    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = ()
    """The provider's rate-limit response headers, each with what it limits. A test's
    `rate_limits` replaces the values of these; a protocol that reports none lists none."""

    def routes(self) -> tuple[Route, ...]:
        """The paths and methods this codec serves."""
        raise NotImplementedError

    def parse(self, request: IncomingRequest) -> RequestDescription:
        """Read a request into the common request description."""
        raise NotImplementedError

    def encode(self, plan: ResponsePlan) -> Response:
        """The non-streaming response."""
        raise NotImplementedError

    def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        """The frames of the streaming response, in order."""
        raise NotImplementedError

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        """The headers of the streaming response."""
        raise NotImplementedError

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        """The protocol's own error event inside a stream that already started."""
        raise NotImplementedError

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        """The protocol's status, headers and body for an error kind."""
        raise NotImplementedError


def json_response(
    body: object, headers: Sequence[tuple[str, str]] = (), status: int = 200
) -> Response:
    """A JSON response, with the headers a codec adds on top of `content-type`."""
    if not any(name.lower() == "content-type" for name, _ in headers):
        headers = (("content-type", "application/json"), *headers)
    return Response(status=status, headers=tuple(headers), body=jsonio.dumps(body).encode())


def error_status(kind: ErrorKind, status: int | None) -> int:
    """The status an error answer is sent with: the one the test named, else the kind's own."""
    return ERROR_STATUS[kind] if status is None else status
