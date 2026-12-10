"""The ASGI app: a request goes to a codec, and the answer carries the core behaviour.

The server owns no protocol knowledge. It matches the request's path against the routes of the
registered codecs, with any path prefix in front of the route taken as the request's label, and
asks the codec to parse the request. `core` then finds the directive, builds the plan and sends
it back through the codec.

It also serves the control endpoints under `/stuntllm`: the request log and its reset.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl

from starlette.requests import Request
from starlette.types import Receive, Scope, Send

from stuntllm import __version__
from stuntllm.core import jsonio
from stuntllm.core.directives import (
    URL_NAME,
    Directive,
    DirectiveError,
    Resolved,
    resolve_directive,
)
from stuntllm.core.faults import ErrorKind, Failure, FaultBook, answer
from stuntllm.core.plan import RequestDescription, build_plan, counted
from stuntllm.core.prompt_cache import PromptCache
from stuntllm.core.recorder import Recorder
from stuntllm.core.response import Response
from stuntllm.core.usage import Usage
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.protocols.registry import default_codecs

logger = logging.getLogger("stuntllm")

CONTROL_PATH = "/stuntllm"
"""Where the control endpoints live; no provider route starts with it."""
MAX_BODY_BYTES = 64 * 1024 * 1024
"""The largest request body the server reads; a larger one is answered with 413."""


class ConnectionDroppedError(RuntimeError):
    """The server could not close the connection itself.

    Closing a connection is not part of ASGI. On uvicorn the server reaches the connection
    through the request cycle; anywhere else this is raised instead, and the server around the
    app decides what the client sees.
    """


def find_transport(*callables: Callable[..., object]) -> asyncio.Transport | None:
    """The connection's transport, when the server is uvicorn.

    uvicorn does not hand an application its connection. The request cycle, the object behind
    the `send` and `receive` callables it passes, owns the transport. Middleware may pass
    wrappers on instead, so bound methods and closure cells are followed, within a bound.
    """
    for callable_ in callables:
        transport = _transport_in(callable_, 0)
        if transport is not None:
            return transport
    return None


def _transport_in(value: object, depth: int) -> asyncio.Transport | None:
    if depth > 8 or value is None:
        return None
    if isinstance(value, asyncio.Transport):
        return value
    # A bound method leads to its owner, any object may own the transport, and a closure
    # leads to what it captured.
    owner = getattr(value, "__self__", None)
    if owner is not None and owner is not value:
        transport = _transport_in(owner, depth + 1)
        if transport is not None:
            return transport
    transport = getattr(value, "transport", None)
    if transport is not None:
        found = _transport_in(transport, depth + 1)
        if found is not None:
            return found
    for cell in getattr(value, "__closure__", None) or ():
        try:
            content: object = cell.cell_contents
        except ValueError:
            continue
        found = _transport_in(content, depth + 1)
        if found is not None:
            return found
    return None


class AsgiConnection:
    """`core.faults.Connection` for ASGI."""

    def __init__(self, send: Send, receive: Receive) -> None:
        self._send = send
        self._receive = receive
        self.started = False

    async def start(self, status: int, headers: Sequence[tuple[str, str]]) -> None:
        raw = [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers]
        await self._send({"type": "http.response.start", "status": status, "headers": raw})
        self.started = True

    async def write(self, data: bytes) -> None:
        if data:
            await self._send({"type": "http.response.body", "body": data, "more_body": True})

    async def finish(self) -> None:
        await self._send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(self, response: Response) -> None:
        """A complete response, with its length declared."""
        length = str(len(response.body))
        await self.start(response.status, (*response.headers, ("content-length", length)))
        await self.write(response.body)
        await self.finish()

    async def drop(self) -> None:
        """Close the connection without ending the response."""
        self._transport().close()
        await self._settle()

    async def reset(self) -> None:
        """Reset the connection."""
        self._transport().abort()
        await self._settle()

    def _transport(self) -> asyncio.Transport:
        transport = find_transport(self._send, self._receive)
        if transport is None:
            raise ConnectionDroppedError("this server does not let the app close the connection")
        return transport

    async def _settle(self) -> None:
        # Let the server notice that the connection is gone, so that it does not report a
        # response cut on purpose as one the application failed to complete.
        for _ in range(5):
            await asyncio.sleep(0)
            owner = getattr(self._send, "__self__", None)
            if getattr(owner, "disconnected", True):
                break


@dataclass(frozen=True)
class Routed:
    """How a path matched: the route, its path parameters and what came in front of it."""

    codec: Codec
    route: Route
    params: dict[str, str]
    prefix: tuple[str, ...]
    method_allowed: bool = True

    @property
    def label(self) -> str:
        """The path prefix in front of the route, without the segments that carry a directive."""
        return "/".join(segment for segment in self.prefix if not is_directive_segment(segment))


def is_directive_segment(segment: str) -> bool:
    return segment.startswith(f"{URL_NAME}=")


def path_segments(path: str) -> tuple[str, ...]:
    return tuple(segment for segment in path.split("/") if segment)


@dataclass
class _Outcome:
    """What the request asked, kept until its entry in the log can be completed."""

    model: str = ""
    stream: bool = False
    resolved: Resolved = field(default_factory=Resolved)
    usage: Usage | None = None


class Stuntllm:
    """The ASGI application."""

    def __init__(
        self,
        codecs: Sequence[Codec] | None = None,
        *,
        recorder: Recorder | None = None,
        fault_book: FaultBook | None = None,
        prompt_cache: PromptCache | None = None,
        control_path: str = CONTROL_PATH,
        max_body_bytes: int = MAX_BODY_BYTES,
        access_log: bool = True,
    ) -> None:
        self.codecs: tuple[Codec, ...] = (
            tuple(codecs) if codecs is not None else tuple(default_codecs())
        )
        self.recorder = recorder if recorder is not None else Recorder()
        self.faults = fault_book if fault_book is not None else FaultBook()
        self.prompt_cache = prompt_cache if prompt_cache is not None else PromptCache()
        self.control_path = "/" + control_path.strip("/")
        self.max_body_bytes = max_body_bytes
        self.access_log = access_log
        self.routes: tuple[tuple[Codec, Route], ...] = tuple(
            (codec, route) for codec in self.codecs for route in codec.routes()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind == "lifespan":
            await _lifespan(receive, send)
        elif kind == "http":
            await self.handle(scope, receive, send)
        elif kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})

    # --- one request ---

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer one HTTP request."""
        request = Request(scope, receive)
        path = request.url.path
        method = str(scope["method"])
        if path.rstrip("/") == self.control_path or path.startswith(self.control_path + "/"):
            await self._control(request, send)
            return
        connection = AsgiConnection(send, receive)
        routed = self.route(method, path)
        headers = _headers(scope)
        body = await self._read_body(request)
        codec = routed.codec if routed is not None and routed.method_allowed else None
        arrival = self.recorder.start(
            method=method,
            path=path,
            label="" if routed is None else routed.label,
            protocol="" if codec is None else codec.name,
            headers=headers,
            body=body or b"",
        )
        outcome = _Outcome()
        status = 0
        try:
            if body is None:
                status = await _reject(send, 413, "the request body is too large", close=True)
            elif routed is None:
                status = await _reject(
                    send, 404, f"No route for {method} {path}.", routes=self._routes()
                )
            elif not routed.method_allowed:
                status = await _reject(
                    send,
                    405,
                    f"{routed.route.path} takes {routed.route.method} only.",
                    allow=routed.route.method,
                )
            else:
                status, outcome = await self._answer(routed, scope, headers, body, connection)
        except ConnectionDroppedError:
            raise
        except Exception:
            logger.exception("internal error while answering %s %s", method, path)
            status = 500
            if not connection.started:
                fallback = codec.error(ErrorKind.SERVER_ERROR) if codec else None
                if fallback is not None:
                    await connection.send(fallback)
                else:
                    await _reject(send, 500, "internal error")
        self.recorder.finish(
            arrival,
            model=outcome.model,
            stream=outcome.stream,
            resolved=outcome.resolved,
            status=status,
            usage=outcome.usage,
        )
        if self.access_log:
            logger.info("%s %s -> %s", method, path, status or "dropped")

    async def _answer(
        self,
        routed: Routed,
        scope: Scope,
        headers: tuple[tuple[str, str], ...],
        body: bytes,
        connection: AsgiConnection,
    ) -> tuple[int, _Outcome]:
        """Parse, resolve the directive, build the plan and send it; say what was asked."""
        codec = routed.codec
        query = _query(scope)
        incoming = IncomingRequest(
            method=str(scope["method"]),
            path=routed.route.path,
            operation=routed.route.operation,
            params=routed.params,
            query=query,
            headers=headers,
            body=body,
        )
        try:
            description = codec.parse(incoming)
        except RefusedError as refused:
            response = codec.error(refused.kind, refused.message)
            await connection.send(response)
            return response.status, _Outcome()
        outcome = _Outcome(model=description.model, stream=description.stream)
        try:
            resolved = resolve_directive(
                body=description.body_markers, path=routed.prefix, query=query, headers=headers
            )
        except DirectiveError as exc:
            response = codec.error(ErrorKind.INVALID_REQUEST, str(exc))
            await connection.send(response)
            return response.status, outcome
        outcome.resolved = resolved
        directive = resolved.directive
        failure = self.faults.should_fail(
            directive.fault,
            label=routed.label,
            fail_on=directive.fail_on,
            fail_times=directive.fail_times,
            tag=directive.tag,
        )
        usage = (
            self._counted_usage(directive, description, routed.label)
            if _is_answered(failure)
            else None
        )
        plan = build_plan(
            directive, description, channel=resolved.channel, failure=failure, usage=usage
        )
        status = await answer(plan, codec, connection, limit_headers=codec.rate_limit_headers)
        outcome.usage = plan.usage if 0 < status < 400 else None
        return status, outcome

    def _counted_usage(
        self, directive: Directive, description: RequestDescription, label: str
    ) -> Usage | None:
        """The usage of a `cache: "auto"` directive, whose input side is counted from the
        prompt; None for every other directive."""
        if directive.cache is None or description.cache_style is None:
            return None
        served = self.prompt_cache.serve(label, description.prompt, description.cache_style)
        return counted(
            directive,
            input_tokens=served.input_tokens,
            output_tokens=directive.output,
            cache_read_tokens=served.cache_read_tokens,
            cache_write_tokens=served.cache_write_tokens,
        )

    def route(self, method: str, path: str) -> Routed | None:
        """The route a path names, with any prefix in front of it.

        When more than one route fits, the longer one wins, and among those of one length the
        one with fewer path parameters. A route that fits but takes another method is returned
        with `method_allowed` False.
        """
        segments = path_segments(path)
        best: Routed | None = None
        best_score = (-1, 0)
        for codec, route in self.routes:
            pattern = route.segments
            if not pattern or len(pattern) > len(segments):
                continue
            params = route.matches(segments[len(segments) - len(pattern) :])
            if params is None:
                continue
            score = (len(pattern), -route.parameters)
            if score > best_score:
                prefix = segments[: len(segments) - len(pattern)]
                best = Routed(codec, route, params, prefix, method == route.method)
                best_score = score
        return best

    async def _read_body(self, request: Request) -> bytes | None:
        """The whole request body, or None when it is over the limit."""
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > self.max_body_bytes:
                return None
            chunks.append(chunk)
        return b"".join(chunks)

    # --- control endpoints ---

    async def _control(self, request: Request, send: Send) -> None:
        remainder = request.url.path[len(self.control_path) :].strip("/")
        method = request.method
        if method == "GET" and remainder in ("", "health"):
            body: dict[str, Any] = {
                "ok": True,
                "version": __version__,
                "protocols": [codec.name for codec in self.codecs],
            }
        elif method == "GET" and remainder == "requests":
            params = request.query_params
            entries = self.recorder.entries(tag=params.get("tag"), label=params.get("label"))
            limit = params.get("limit", "")
            if limit.isdigit():
                entries = entries[-int(limit) :] if int(limit) else []
            body = {"requests": entries, "count": len(entries)}
        elif method == "POST" and remainder == "reset":
            self.reset()
            body = {"ok": True}
        else:
            await _reject(send, 404, f"No control endpoint for {method} {request.url.path}.")
            return
        await _send_bytes(send, 200, jsonio.dumps(body).encode())

    def reset(self) -> None:
        """Forget every request received and every fault spent."""
        self.recorder.reset()
        self.faults.reset()
        self.prompt_cache.reset()

    def _routes(self) -> list[str]:
        return sorted({f"{route.method} {route.path}" for _, route in self.routes})


def _is_answered(failure: Failure | None) -> bool:
    """Whether the request gets an answer rather than an error.

    A prompt is served only by an answered request, so only an answered one can be cached.
    """
    if failure is None:
        return True
    kind = failure.kind
    return not isinstance(kind, ErrorKind) or kind is ErrorKind.CONTENT_FILTER


def _headers(scope: Scope) -> tuple[tuple[str, str], ...]:
    """The request headers, names lower-cased."""
    return tuple(
        (name.decode("latin-1").lower(), value.decode("latin-1"))
        for name, value in scope.get("headers", [])
    )


def _query(scope: Scope) -> tuple[tuple[str, str], ...]:
    """The query parameters, names lower-cased."""
    raw = scope.get("query_string", b"").decode("latin-1")
    return tuple((name.lower(), value) for name, value in parse_qsl(raw, keep_blank_values=True))


async def _send_bytes(
    send: Send, status: int, body: bytes, headers: Sequence[tuple[str, str]] = ()
) -> None:
    """A complete response written straight to the connection."""
    raw = [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers]
    declared = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
    ]
    await send({"type": "http.response.start", "status": status, "headers": [*raw, *declared]})
    await send({"type": "http.response.body", "body": body})


async def _reject(
    send: Send,
    status: int,
    message: str,
    *,
    routes: Sequence[str] = (),
    allow: str | None = None,
    close: bool = False,
) -> int:
    """A request the server itself refuses: no codec is involved in these."""
    kind = "not_found" if status == 404 else "invalid_request"
    error: dict[str, Any] = {"message": message, "type": kind}
    if routes:
        error["routes"] = list(routes)
    headers: list[tuple[str, str]] = []
    if allow:
        headers.append(("allow", allow))
    if close:
        headers.append(("connection", "close"))
    await _send_bytes(send, status, jsonio.dumps({"error": error}).encode(), headers)
    return status


async def _lifespan(receive: Receive, send: Send) -> None:
    while True:
        message = await receive()
        if message["type"] == "lifespan.startup":
            await send({"type": "lifespan.startup.complete"})
        elif message["type"] == "lifespan.shutdown":
            await send({"type": "lifespan.shutdown.complete"})
            return


def build_app(codecs: Sequence[Codec] | None = None, **options: Any) -> Stuntllm:
    """The ASGI app, serving `codecs` or every registered protocol."""
    return Stuntllm(codecs, **options)
