"""The codec interface: the one contract every protocol implements.

A codec is one protocol. Its `parse` reads a request into a `RequestDescription`, which is all
`core` may know about the request. Its other methods are the `Encoder` half: they turn a
`ResponsePlan` into the protocol's wire format. A codec imports `core` and `transports`, never
another codec; what several protocols share lives in a library module (see `openai_compat`).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from stuntllm.core import bodies, jsonio
from stuntllm.core.directives import (
    Channel,
    Directive,
    DirectiveError,
    Resolved,
    parse_directive,
    resolve_directive,
)
from stuntllm.core.faults import ErrorKind
from stuntllm.core.instances import Shared
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response


@dataclass(frozen=True)
class Route:
    """One path a codec serves. A `{name}` segment is a parameter, captured by name.

    A parameter may be followed by a verb, `{model}:generateContent`, which the segment must
    end with; and `{name...}`, last, captures the rest of the path, joined by `/`, for an id
    that has slashes of its own such as an ARN.
    """

    method: str
    path: str
    operation: str
    """What the route does, such as `messages`; the codec tells its methods apart by it."""
    socket: bool = False
    """The route is a WebSocket conversation: its GET is a handshake, not a request for a body."""
    param_prefix: str = ""
    """What every parameter of the route has to start with, and be longer than, as a vendor's
    ids do (`resp_`). A segment without it is not the route's: a label in front of another
    route may then end in the word this route starts with."""

    def __post_init__(self) -> None:
        if not self.path.startswith("/"):
            raise ValueError(f"a route path starts with a slash: {self.path}")
        if self.socket and self.method != "GET":
            raise ValueError("a socket route is reached by a GET handshake")

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(segment for segment in self.path.split("/") if segment)

    @property
    def parameters(self) -> int:
        return sum(1 for segment in self.segments if _is_parameter(segment))

    @property
    def rest(self) -> bool:
        """Whether a segment captures the rest of the path."""
        return self._rest_at >= 0

    @property
    def _rest_at(self) -> int:
        """Where in the pattern the rest parameter is, or -1 when there is none."""
        return next((at for at, segment in enumerate(self.segments) if _is_rest(segment)), -1)

    @property
    def literal(self) -> int:
        """How many characters of the pattern are literal. The more there are, the more
        specific the route, which settles between routes of one length."""
        return sum(
            len(segment) if (parameter := _parameter(segment)) is None else len(parameter[1])
            for segment in self.segments
        )

    def matches(self, segments: Sequence[str]) -> dict[str, str] | None:
        """The path parameters when `segments` is this route, else None."""
        pattern = self.segments
        if not pattern or len(segments) < len(pattern):
            return None
        rest = self._rest_at
        if rest < 0 and len(segments) != len(pattern):
            return None
        # The parameter at `split` takes one segment, or everything up to the segments the
        # pattern ends with when it is a rest parameter.
        split = rest if rest >= 0 else len(pattern) - 1
        trailing = len(pattern) - split - 1
        matched = _match_all(pattern[:split], segments[:split])
        middle = segments[split : len(segments) - trailing]
        taken = _capture(pattern[split], "/".join(middle))
        ended = _match_all(pattern[split + 1 :], segments[len(segments) - trailing :])
        if matched is None or taken is None or ended is None:
            return None
        params = {**matched, **taken, **ended}
        prefix = self.param_prefix
        if prefix and not all(
            value.startswith(prefix) and len(value) > len(prefix) for value in params.values()
        ):
            return None
        return params


def _is_parameter(segment: str) -> bool:
    return segment.startswith("{") and "}" in segment


def _is_rest(segment: str) -> bool:
    parameter = _parameter(segment)
    return parameter is not None and parameter[0].endswith("...")


def _parameter(segment: str) -> tuple[str, str] | None:
    """A parameter segment as `(name, the verb that must follow it)`, or None for a literal.
    A name that ends in `...` captures the rest of the path, which `_is_rest` says."""
    if not _is_parameter(segment):
        return None
    name, _, verb = segment[1:].partition("}")
    return name, verb


def _capture(expected: str, actual: str) -> dict[str, str] | None:
    """What one segment of the path gives the pattern segment it is matched against."""
    parameter = _parameter(expected)
    if parameter is None:
        return {} if expected == actual else None
    name, verb = parameter
    if verb and not actual.endswith(verb):
        return None
    return {name.removesuffix("..."): actual[: len(actual) - len(verb)]}


def _match_all(pattern: Sequence[str], segments: Sequence[str]) -> dict[str, str] | None:
    """What the first segments of a path give a run of the pattern, else None."""
    params: dict[str, str] = {}
    for expected, actual in zip(pattern, segments, strict=True):
        captured = _capture(expected, actual)
        if captured is None:
            return None
        params.update(captured)
    return params


@dataclass(frozen=True)
class Operation:
    """One thing a protocol does, as the coverage table lists it (`stuntllm.coverage`)."""

    name: str
    routes: tuple[Route, ...]
    """The paths and methods that reach it."""
    params: Mapping[str, str] = field(default_factory=dict)
    """Path parameters a request for it carries, where they and not the route say which
    operation it is, as a Gemini model's `:method` does."""

    def example(self) -> IncomingRequest:
        """A request for this operation with nothing in it, to ask a codec about it."""
        route = self.routes[0]
        return IncomingRequest(
            method=route.method,
            path=route.path,
            operation=route.operation,
            params=dict(self.params),
            query=(),
            headers=(),
            body=b"",
        )


@dataclass(frozen=True)
class IncomingRequest:
    """One request as the server hands it to the codec: its route is matched, its body read.

    A request of a WebSocket conversation carries `session`, the state the codec's `open` made
    for that conversation; the handshake is one too, made before there is any.
    """

    method: str
    path: str
    operation: str
    """What the matched route does."""
    params: dict[str, str]
    query: tuple[tuple[str, str], ...]
    headers: tuple[tuple[str, str], ...]
    """Header names and values, the names lower-cased."""
    body: bytes
    session: object | None = None
    label: str = ""
    """The path prefix in front of the route, which keeps one test's state from another's."""
    account: str = ""
    """Whose credential the request carries, where the server takes each for an account of its
    own (`partition_by_credential`); else empty."""
    reasoning_content: bool = False
    """Whether the model it names is declared to take what DeepSeek's thinking mode adds to Chat
    Completions (`supports_reasoning_content`): `thinking`, and `reasoning_content` on `assistant`
    messages. OpenAI's own schema refuses both."""

    @property
    def json(self) -> dict[str, Any] | None:
        """The body as a JSON object, or None when it is empty or not a JSON object."""
        return jsonio.object_of(self.body)

    @property
    def form(self) -> bodies.Form | None:
        """The `multipart/form-data` body of the request; None for any other body."""
        return bodies.read_form(self.body, self.header("content-type"))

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
    ErrorKind.USAGE_LIMIT: 429,
    ErrorKind.USAGE_NOT_INCLUDED: 429,
}
"""The status an error kind usually has; a codec overrides where its provider differs."""


class RefusedError(Exception):
    """The codec refuses the request: `kind` is the error to answer, `message` its text."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def refuse_spec(problems: Sequence[str]) -> None:
    """Refuse the request as its vendor's spec says to, when the spec found problems.

    A codec checks the decoded body against the vendor's request schema (`stuntllm.specs`)
    before it describes the request; the schema's first problem — the vendors name the
    first thing wrong, not every one — becomes the refusal's message, in the vendor's
    words. An empty list means the body is a request the vendor takes, and this raises
    nothing.
    """
    if problems:
        raise RefusedError(ErrorKind.INVALID_REQUEST, problems[0])


ShapeKeys = Callable[[str, RequestDescription, Shared], dict[str, Any] | None]


def shapes_of(
    shape_keys: ShapeKeys | None,
    label: str,
    lines: Iterable[tuple[int, RequestDescription]],
) -> dict[int, dict[str, Any]]:
    """The content the stand-in answers each line of one request with, by the line's position,
    where it shapes one. They are filled together, so what they cost is bounded for the request
    that brings the lines, and filled then, so that no later request pays for them. A line with
    a directive of its own is answered by that, so no shape of it is filled."""
    if shape_keys is None:
        return {}
    shared = Shared()
    found: dict[int, dict[str, Any]] = {}
    for number, description in lines:
        try:
            if resolve_directive(body=description.body_markers).channel is not None:
                continue
        except DirectiveError:
            continue
        keys = shape_keys(label, description, shared)
        if keys is not None:
            found[number] = keys
    return found


def under_shape(
    resolved: Resolved,
    keys: dict[str, Any] | None,
    defaults: Mapping[str, object] | None,
) -> Resolved:
    """A request with no directive of its own, answered in the shape it forces: `keys` are the
    stand-in's content for it, under the defaults table's keys as the server lays them."""
    if keys is None or resolved.channel not in (None, Channel.DEFAULTS):
        return resolved
    directive = parse_directive({**keys, **(defaults or {})}, resolved.channel or Channel.BODY)
    return Resolved(directive, resolved.channel)


class Codec:
    """Base class of every codec. Subclasses set `name` and implement every method."""

    name: ClassVar[str] = ""
    """The protocol's name, as the request log records it."""

    credential: ClassVar[bool] = False
    """The route takes a credential and not a model, as a token endpoint does. A provider a
    configuration declares gates its routes by the protocols it serves; it does not gate this
    one, which every client of every provider may reach under its prefix."""

    hides_body: ClassVar[bool] = False
    """The body carries credentials, as a token request's carries a refresh token and a client
    secret. The request log keeps its size and its type, and not one byte of it, and keeps no
    answer of the codec's either."""

    def spec_of(self, request: IncomingRequest) -> Callable[[object], list[str]] | None:
        """The vendor's request schema for this operation, as a validator, or `None` where
        the protocol carries no schema yet.

        The server checks the decoded wire body against it before the codec parses; a body
        the vendor would refuse is refused there, in the vendor's words, and never reaches
        `parse` — whose unit tests may send partial or exotic bodies on purpose."""
        return None

    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = ()
    """The provider's rate-limit response headers, each with what it limits. A test's
    `rate_limits` replaces the values of these; a protocol that reports none lists none."""

    answers: ClassVar[frozenset[ErrorKind]] = frozenset()
    """The subscription limits this protocol has a way to say in its own format. A plan that
    carries any other is answered as `rate_limit`, before it reaches the codec."""

    usage_headers: ClassVar[tuple[RateLimitHeader, ...]] = ()
    """The provider's subscription-usage response headers, each as `(header name, window,
    value)`. One is sent only when the test set its value in `rate_limits`."""

    defaults: Mapping[str, object] | None = None
    """The keys a request gets wherever its own directive lacks one, as `parse_defaults` read
    them. The server sets it on each codec. A codec that resolves a directive with no server
    call in between, as a batch codec does for each of its lines, merges them itself.
    None when the server was given none."""

    standing_in: bool = False
    """Providers are declared, so the mock stands in for vendors and may refuse what only a
    vendor's state can tell. The server sets it on each codec."""

    line_refusal: Callable[[str, str, str], tuple[str, bool] | None] | None = None
    """With providers declared, `Vendors.line_refusal`, which the server sets on each codec: a
    batch codec asks it of each line's model, with the label of the request that creates the
    batch."""
    shape_keys: ShapeKeys | None = None
    """With providers declared, the content the stand-in answers a request's forced shape
    with, by the request's label and description; None where it does not shape one. The server
    sets it on each codec, for one that answers requests with no server call in between, as a
    batch codec does."""

    def routes(self) -> tuple[Route, ...]:
        """The paths and methods this codec serves."""
        raise NotImplementedError

    def operations(self) -> tuple[Operation, ...]:
        """What the codec does, each with the routes that reach it: by default one operation
        for each name its routes carry."""
        named: dict[str, list[Route]] = {}
        for route in self.routes():
            named.setdefault(route.operation, []).append(route)
        return tuple(Operation(name, tuple(routes)) for name, routes in named.items())

    def operation_of(self, request: IncomingRequest) -> str:
        """Which of `operations()` a request is for."""
        return request.operation

    def parse(self, request: IncomingRequest) -> RequestDescription:
        """Read a request into the common request description."""
        raise NotImplementedError

    def settle(self, request: RequestDescription, directive: Directive) -> RequestDescription:
        """Let the codec's state move now that the request's directive is known, and say what
        the answer carries.

        The server calls it after `parse` and before the plan is built, and only for a request
        that gets an answer. What comes back is what the plan is built from: a codec whose
        answer is metered in something it knows only once its state has moved, such as a video
        that completes on this request, says so there through `seconds`. A codec that needs
        nothing of the kind returns the request as it is.
        """
        return request

    def takes_objects(self, request: RequestDescription) -> bool:
        """Whether this request's answer holds a tool call's input as an object, where a
        string of `arguments` that is none has no place."""
        return False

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

    def failed(self, plan: ResponsePlan, retry_after: int | None) -> Response:
        """How the error a plan carries is answered: by default as `error` answers its kind.
        A codec whose routes speak more than one vendor's error format picks the format by
        the plan's request."""
        assert plan.error is not None
        return self.error(plan.error, plan.error_message, plan.error_status, retry_after)

    def limit_error(self, plan: ResponsePlan) -> Response:
        """The protocol's status, headers and body for a subscription limit the codec answers
        (`plan.error` is in `answers`). Only such a codec is asked."""
        raise NotImplementedError

    def refuses(
        self, request: IncomingRequest, kind: ErrorKind, message: str | None = None
    ) -> Response:
        """How a request the server refuses is answered: its own `error`.

        The server has the request in hand here and not when it calls `error`, so a codec
        whose routes speak more than one vendor's error format picks the format by the
        request. Every other codec answers as `error` does.
        """
        return self.error(kind, message)

    def refused(self, request: IncomingRequest, error: RefusedError) -> Response:
        """How a refusal the codec raised itself is answered: by default as `refuses` answers
        its kind and message. A codec whose refusal says more raises a subclass and reads it
        here."""
        return self.refuses(request, error.kind, error.message)

    def not_found(self, message: str) -> Response:
        """The protocol's own answer to a request for something that is not there, said in
        `message`: a path it does not serve, or one a provider declared in the configuration
        does not.

        The default is its refusal's format at 404, which is what OpenAI answers an unknown
        path with. A vendor whose 404 has a type of its own overrides it.
        """
        return self.error(ErrorKind.INVALID_REQUEST, message, status=404)

    def model_not_found(self, request: IncomingRequest, model: str) -> Response:
        """The protocol's own answer to a request for a model the provider does not know:
        Anthropic's 404 `not_found_error`, OpenAI's 404 `model_not_found`, Bedrock's 400
        `ValidationException`, and so on. The default is `not_found`, naming the model."""
        return self.not_found(f"model: {model}")

    def names_model(self, request: IncomingRequest) -> bool:
        """Whether a request of this operation names a model, which a declared provider then
        has to know. One that lists, reads, cancels or deletes something kept names none, nor
        does an upload, nor a batch whose lines each name their own: a codec with such an
        operation says so here, and the provider's prefix and protocols alone admit it."""
        return True

    def open(self, request: IncomingRequest) -> object | None:
        """The state of one conversation on the codec's socket routes.

        The server calls it once, after the handshake of a socket route is matched, and hands
        the same object back in the `session` of the handshake and of every event that
        follows. A codec that serves no socket route has none.
        """
        return None

    def reset(self) -> None:
        """Forget every stateful thing the codec keeps between requests, such as jobs and
        files. The reset endpoint calls it on every codec."""

    def claims(self, headers: Sequence[tuple[str, str]]) -> bool | None:
        """Whether a request is this codec's when its route ties with another codec's.

        Two providers can serve one path, as `/v1/files` is served by OpenAI and by Anthropic,
        and on one mock the headers say which of them a client means. True is "it is mine",
        False "it is not mine", None no opinion; a claim beats an opinion and an opinion beats a
        denial, and among equals the codec registered first keeps the route. A codec that never
        ties needs none of this.
        """
        return None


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
