"""The ASGI app: a request goes to a codec, and the answer carries the core behaviour.

The server owns no protocol knowledge. It matches the request's path against the routes of the
registered codecs, with any path prefix in front of the route taken as the request's label, and
asks the codec to parse the request. `core` then finds the directive, builds the plan and sends
it back through the codec.

It also serves the control endpoints under `/stuntllm`: the request log and its reset.

A WebSocket conversation goes the same way, request by request: the handshake, then each event.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import Any
from urllib.parse import parse_qsl, unquote

from starlette.requests import Request
from starlette.types import Receive, Scope, Send
from uvicorn.protocols.utils import ClientDisconnected

from stuntllm import __version__, coverage
from stuntllm.core import credentials, jsonio
from stuntllm.core.directives import (
    URL_NAME,
    Channel,
    Directive,
    DirectiveError,
    Resolved,
    channel_of,
    parse_defaults,
    parse_directive,
    resolve_directive,
)
from stuntllm.core.faults import ErrorKind, Failure, FaultBook, FaultKind, answer
from stuntllm.core.instances import Shared
from stuntllm.core.plan import (
    RequestDescription,
    ResponsePlan,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    arguments_problem,
    build_plan,
    counted,
)
from stuntllm.core.prompt_cache import PromptCache
from stuntllm.core.recorder import Recorder
from stuntllm.core.response import Response
from stuntllm.core.usage import Usage
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, refuse_spec
from stuntllm.protocols.registry import default_codecs
from stuntllm.transports import websocket
from stuntllm.vendors.models import Model, Provider, ProviderError, Refused, Vendors
from stuntllm.vendors.rules import refusal
from stuntllm.vendors.rules.signatures import without_foreign
from stuntllm.vendors.standing import SCRIPTING, shaped_keys, stand_in

logger = logging.getLogger("stuntllm")

CONTROL_PATH = "/stuntllm"
"""Where the control endpoints live; no provider route starts with it."""
MAX_BODY_BYTES = 64 * 1024 * 1024
"""The largest request body the server reads; a larger one is answered with 413."""

INPUT_SIDE = frozenset({"input", "cache_read", "cache_write"})
"""The directive's keys for the input side of a usage, which `cache: "auto"` counts whole."""

COUNT_OPERATION = "count_tokens"
"""How every codec that counts tokens names its operation. A count measures a prompt and
caches none of it."""


class ConnectionDroppedError(RuntimeError):
    """The server could not close the connection itself.

    Closing a connection is not part of ASGI. On uvicorn the server reaches the connection
    through the request cycle; anywhere else this is raised instead, and the server around the
    app decides what the client sees.
    """


class ClientLeftError(Exception):
    """The client closed the connection while its answer was waiting."""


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


def _nothing() -> None:
    """The note of an answer that no request of the log is waiting for."""


class AsgiConnection:
    """`core.faults.Connection` for ASGI.

    The last of an answer's messages is kept back and sent by what ends the answer, after
    `ending` has been called. So a client that has read a whole answer is always behind that
    call, and the note that the request is on its way out is never made too late.
    """

    def __init__(self, send: Send, receive: Receive) -> None:
        self._send = send
        self._receive = receive
        self.started = False
        self.status = 0
        """The status the client has been given; 0 before the answer starts."""
        self._gone: asyncio.Task[bool] | None = None
        self._held: bytes | None = None
        self.ending: Callable[[], None] = _nothing

    async def start(self, status: int, headers: Sequence[tuple[str, str]]) -> None:
        raw = [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers]
        await self._send({"type": "http.response.start", "status": status, "headers": raw})
        self.started = True
        self.status = status

    async def write(self, data: bytes) -> None:
        if data:
            held, self._held = self._held, data
            if held is not None:
                await self._emit(held)

    async def flush(self) -> None:
        """Send the message kept back now: a paced stream waits before its next one."""
        await self._release()

    async def sleep(self, seconds: float) -> None:
        """Wait, or raise `ClientLeftError` as soon as the client closes the connection.

        Only for an HTTP request whose body has been read: all `receive` has left to say then
        is that the client is gone. A server drops what is sent after that without a word, so
        this is the one way to learn it. A `receive` that says anything else, or fails, is not
        watched any further, and the wait runs its full length.
        """
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        if self._gone is None:
            self._gone = asyncio.create_task(self._disconnect())
        loop = asyncio.get_running_loop()
        until = loop.time() + seconds
        done, _ = await asyncio.wait((self._gone,), timeout=seconds)
        if done:
            if self._gone.result():
                raise ClientLeftError
            await asyncio.sleep(max(0.0, until - loop.time()))

    async def close(self) -> None:
        """Stop watching for the client, if a wait started to."""
        watcher, self._gone = self._gone, None
        if watcher is not None:
            watcher.cancel()
            await asyncio.wait((watcher,))

    async def _disconnect(self) -> bool:
        """Whether the next thing `receive` says is that the client has gone."""
        try:
            return bool((await self._receive())["type"] == "http.disconnect")
        except Exception:
            return False

    async def finish(self) -> None:
        self.ending()
        await self._release()
        await self._send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(self, response: Response) -> None:
        """A complete response, with its length declared."""
        length = str(len(response.body))
        await self.start(response.status, (*response.headers, ("content-length", length)))
        await self.write(response.body)
        await self.finish()

    async def drop(self) -> None:
        """Close the connection without ending the response."""
        transport = self._transport()
        self.ending()
        await self._release()
        transport.close()
        await self._settle()

    async def reset(self) -> None:
        """Reset the connection."""
        transport = self._transport()
        self.ending()
        await self._release()
        transport.abort()
        await self._settle()

    async def _release(self) -> None:
        """Send the message kept back, if there is one."""
        held, self._held = self._held, None
        if held is not None:
            await self._emit(held)

    async def _emit(self, data: bytes) -> None:
        await self._send({"type": "http.response.body", "body": data, "more_body": True})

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


class SocketConnection(AsgiConnection):
    """`core.faults.Connection` for one answer of a WebSocket conversation.

    An answer is a run of events, each one text message. `start` does nothing, and `finish`
    only sends the event kept back: the conversation goes on after an answer. `drop` and
    `reset` close the connection underneath the socket, so the client gets no close frame,
    as it does not when a server goes away.
    """

    def __init__(self, channel: websocket.Channel) -> None:
        super().__init__(channel.send, channel.receive)
        self.channel = channel
        self.gone = False

    async def start(self, status: int, headers: Sequence[tuple[str, str]]) -> None:
        self.started = True

    async def sleep(self, seconds: float) -> None:
        # The next message of a conversation is the client's to send, not a sign it left.
        await asyncio.sleep(seconds)

    async def _emit(self, data: bytes) -> None:
        await self.channel.write(data.decode())

    async def finish(self) -> None:
        self.ending()
        await self._release()

    async def drop(self) -> None:
        self.gone = True
        await super().drop()

    async def reset(self) -> None:
        self.gone = True
        await super().reset()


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


def raw_segments(raw: bytes) -> tuple[str, ...]:
    """The segments of a path as the client wrote it, each decoded on its own.

    A `/` the client sent percent-encoded stays inside its segment: a model id that is an
    ARN, with slashes of its own, is one segment then, as the client meant it. A path
    decoded whole would split it, and take the tail of it for the route.
    """
    return tuple(unquote(part) for part in raw.decode("latin-1").split("/") if part)


@dataclass
class _Outcome:
    """What the request asked, kept until its entry in the log can be completed."""

    model: str = ""
    stream: bool = False
    resolved: Resolved = field(default_factory=Resolved)
    usage: Usage | None = None
    answer: dict[str, Any] | None = None
    """What was sent, when the server stands in for vendors: the answer's text, thinking, tool
    calls and stop reason. None for an error, a refusal, or nothing that carried an answer."""
    dropped_thinking: int = 0
    """How many replayed thinking blocks of another account were left out of the prompt."""
    client_left: bool = False
    """Whether the client closed the connection while the answer waited."""


def _logged_call(block: ToolCallBlock) -> dict[str, Any]:
    """A call as the log keeps it, under the names the directive gives it."""
    kept: dict[str, Any] = {"name": block.name}
    if block.raw is None:
        kept["input"] = block.input
    else:
        kept["arguments"] = block.raw
    if block.call_id is not None:
        kept["id"] = block.call_id
    return kept


def answer_of(plan: ResponsePlan) -> dict[str, Any]:
    """The answer a plan carries, as the log keeps it: what was said, thought and called.

    Only what every text protocol can carry; a picture has no place here and is left out.
    """
    return {
        "text": "".join(block.text for block in plan.blocks if isinstance(block, TextBlock)),
        "thinking": "".join(
            block.text for block in plan.blocks if isinstance(block, ThinkingBlock)
        ),
        "tool_calls": [_logged_call(b) for b in plan.blocks if isinstance(b, ToolCallBlock)],
        "stop": str(plan.stop),
    }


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
        defaults: Mapping[str, object] | None = None,
        vendors: Vendors | None = None,
        partition_by_credential: bool = False,
        accept_vendor_signatures: bool = False,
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
        # Each credential is then an account: with its own prompt cache, and thinking blocks
        # that may work in no other.
        self.partition_by_credential = partition_by_credential
        # A replayed thinking block a real vendor signed is then checked for its form alone.
        self.accept_vendor_signatures = accept_vendor_signatures
        # Checked here, where they are given, and not by the first request that lacks a key.
        self.defaults = parse_defaults(defaults) if defaults else None
        for codec in self.codecs:
            codec.defaults = self.defaults
        self.routes: tuple[tuple[Codec, Route], ...] = tuple(
            (codec, route) for codec in self.codecs for route in codec.routes()
        )
        # The vendors the configuration declares; none declared, and nothing below changes.
        self.vendors = vendors if vendors is not None else Vendors()
        if self.vendors.declared:
            served = tuple(codec.name for codec in self.codecs)
            paths = tuple(route.path for _, route in self.routes)
            problem = self.vendors.served_by(served) or self.vendors.shadowed_by(paths)
            if problem is not None:
                raise ProviderError(problem)
        for codec in self.codecs:
            codec.standing_in = self.vendors.declared
            codec.line_refusal = self.vendors.line_refusal if self.vendors.declared else None
            codec.shape_keys = self._shape_keys if self.vendors.declared else None
        # An entry of the log then names the provider that answered it.
        self.recorder.standing_in = self.vendors.declared
        if self.vendors.declared:
            problem = self.vendors.shadowed_by(tuple(route.path for _, route in self.routes))
            if problem is not None:
                raise ValueError(problem)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind == "lifespan":
            await _lifespan(receive, send)
        elif kind == "http":
            await self.handle(scope, receive, send)
        elif kind == "websocket":
            await self.converse(scope, receive, send)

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
        headers = _headers(scope)
        routed = self.route(method, path, headers, raw_path=scope.get("raw_path"))
        body = await self._read_body(request)
        codec = routed.codec if routed is not None and routed.method_allowed else None
        label = "" if routed is None else routed.label
        provider = self._provider_of(label)
        arrival = self.recorder.start(
            method=method,
            path=path,
            label=label,
            protocol="" if codec is None else codec.name,
            headers=headers,
            body=body or b"",
            # A body that carries credentials is kept by its size and its type, and nothing else.
            hidden=codec is not None and codec.hides_body,
        )
        ending = partial(self.recorder.sent, arrival)
        connection.ending = ending
        outcome = _Outcome()
        status = 0
        try:
            if body is None:
                status = await _reject(
                    send, 413, "the request body is too large", close=True, ending=ending
                )
            elif routed is None:
                status = await _reject(
                    send,
                    404,
                    f"No route for {method} {path}.{self._unprefixed(routed)}",
                    routes=self._routes(),
                    ending=ending,
                )
            elif not routed.method_allowed:
                allowed = ", ".join(self.allowed_methods(routed))
                status = await _reject(
                    send,
                    405,
                    f"{routed.route.path} takes {allowed} only.",
                    allow=allowed,
                    ending=ending,
                )
            elif routed.route.socket:
                status = await _reject(
                    send,
                    426,
                    f"{path} is a WebSocket route: connect with the WebSocket protocol.",
                    upgrade=True,
                    ending=ending,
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
                    await _reject(send, 500, "internal error", ending=ending)
        self.recorder.finish(
            arrival,
            model=outcome.model,
            stream=outcome.stream,
            resolved=outcome.resolved,
            status=status,
            usage=outcome.usage,
            provider=provider,
            answer=outcome.answer,
            dropped_thinking=outcome.dropped_thinking,
            client_left=outcome.client_left,
        )
        if self.access_log:
            logger.info("%s %s -> %s", method, path, status or "dropped")

    def _provider_of(self, label: str) -> str | None:
        """The name of the declared provider a label reaches, or None: under none, or when
        none is declared."""
        provider = self.vendors.named(label) if self.vendors.declared else None
        return None if provider is None else provider.name

    def _unprefixed(self, routed: Routed | None) -> str:
        """What a 404 for an unknown route adds when providers are declared: the prefixes
        there are and, when a route matched, that the request's label reached none of them."""
        if not self.vendors.declared:
            return ""
        if routed is not None and self.vendors.named(routed.label) is not None:
            return ""
        prefixes = sorted(provider.prefix for provider in self.vendors.providers)
        if len(prefixes) > 2:
            listed = ", ".join(prefixes[:-1]) + f" and {prefixes[-1]}"
        else:
            listed = " and ".join(prefixes)
        if routed is None:
            return f" The declared provider prefixes are {listed}."
        return (
            f" No provider is declared for the prefix {routed.label!r}: the declared prefixes "
            f"are {listed}."
        )

    def _reaches(self, routed: Routed) -> bool:
        """Whether a declared provider answers a request under this label on this protocol.
        With none declared, every request reaches the mock itself."""
        if not self.vendors.declared:
            return True
        return not isinstance(self.vendors.admit(routed.label, routed.codec.name), Refused)

    # --- a WebSocket conversation ---

    async def converse(self, scope: Scope, receive: Receive, send: Send) -> None:
        """A WebSocket conversation on one of the codecs' socket routes.

        The handshake is the first request, and every event the client sends is another: the
        same directive is looked for, the same plan is built, and the answer goes out as
        events with the plan's fault applied. A path no socket route serves is refused, and
        so is one a declared provider does not serve.
        """
        path = scope.get("path", "")
        headers = _headers(scope)
        routed = self.route("GET", path, headers, raw_path=scope.get("raw_path"))
        codec = (
            routed.codec
            if routed is not None
            and routed.method_allowed
            and routed.route.socket
            and self._reaches(routed)
            else None
        )
        channel = websocket.Channel(receive, send)
        if codec is None or routed is None:
            await channel.close(websocket.CLOSE_REFUSED)
            return
        query = _query(scope)
        try:
            subprotocols = scope.get("subprotocols") or []
            await channel.accept(subprotocols[0] if subprotocols else None)
            handshake = _incoming(routed, "GET", query, headers, b"")
            session = codec.open(handshake)
            connection = SocketConnection(channel)
            answered = await self._exchange(
                codec,
                routed,
                path,
                query,
                headers,
                replace(handshake, session=session),
                connection,
            )
            while answered:
                message = await channel.read()
                if message is None:
                    break
                answered = await self._exchange(
                    codec,
                    routed,
                    path,
                    query,
                    headers,
                    replace(handshake, method="WS", body=message.body, session=session),
                    connection,
                    binary=message.binary,
                )
        except ClientDisconnected:
            pass  # The client went away: nothing more can be answered.

    async def _exchange(
        self,
        codec: Codec,
        routed: Routed,
        path: str,
        query: tuple[tuple[str, str], ...],
        headers: tuple[tuple[str, str], ...],
        incoming: IncomingRequest,
        connection: SocketConnection,
        binary: bool = False,
    ) -> bool:
        """Answer one request of a socket conversation and log it.

        The handshake is logged as the GET it is, with the status 101; an event as a request
        of its own. A binary message is logged as any binary body is, by its size and its
        type. Says whether the socket is still there for the next one.
        """
        arrival = self.recorder.start(
            method=incoming.method,
            path=path,
            label=routed.label,
            protocol=codec.name,
            headers=headers,
            body=incoming.body,
            binary=binary,
        )
        # The connection is one for the whole conversation: each answer notes its own request.
        connection.ending = partial(self.recorder.sent, arrival)
        status = 0
        outcome = _Outcome()
        try:
            status, outcome = await self._serve(routed, incoming, query, headers, connection)
        except ClientDisconnected:
            status = 0  # The client went away before the answer ended.
        except ConnectionDroppedError:
            raise
        except Exception:
            logger.exception("internal error while answering %s %s", incoming.method, path)
            status = 500
            try:
                await connection.send(codec.error(ErrorKind.SERVER_ERROR))
            except ClientDisconnected:
                status = 0
        finally:
            if incoming.method == "GET" and status == 200:
                status = 101
            self.recorder.finish(
                arrival,
                model=outcome.model,
                stream=outcome.stream,
                resolved=outcome.resolved,
                status=status,
                usage=outcome.usage,
                provider=self._provider_of(routed.label),
                answer=outcome.answer,
                dropped_thinking=outcome.dropped_thinking,
            )
        if self.access_log:
            logger.info("%s %s -> %s", incoming.method, path, status or "dropped")
        return not connection.gone

    async def _answer(
        self,
        routed: Routed,
        scope: Scope,
        headers: tuple[tuple[str, str], ...],
        body: bytes,
        connection: AsgiConnection,
    ) -> tuple[int, _Outcome]:
        """Parse, resolve the directive, build the plan and send it; say what was asked."""
        query = _query(scope)
        incoming = _incoming(routed, str(scope["method"]), query, headers, body)
        return await self._serve(routed, incoming, query, headers, connection)

    async def _serve(
        self,
        routed: Routed,
        incoming: IncomingRequest,
        query: tuple[tuple[str, str], ...],
        headers: tuple[tuple[str, str], ...],
        connection: AsgiConnection,
    ) -> tuple[int, _Outcome]:
        """Answer one request, over HTTP or as the events of a socket conversation.

        The declared providers are consulted first: the one the label reaches has to serve
        the protocol the request is written in, and to know the model the request names. The
        codec then parses it, `core` finds the directive and builds the plan, and the answer
        goes back through the codec with the plan's fault applied.
        """
        codec = routed.codec
        outcome = _Outcome()
        provider: Provider | None = None
        if self.vendors.declared and not codec.credential:
            # The provider the label reaches has to serve the protocol the request is
            # written in, and that is known before its body is read. A route that takes a
            # credential is every provider's, and reaches no model.
            reached = self.vendors.admit(routed.label, codec.name)
            if isinstance(reached, Refused):
                return await self._refuse(connection, codec, incoming, reached)
            provider = reached
        account = ""
        if self.partition_by_credential:
            account = credentials.fingerprint(incoming.headers, query)
        incoming = replace(
            incoming,
            label=routed.label,
            account=account,
            reasoning_content=_takes_reasoning_content(provider, incoming),
        )
        try:
            _check_spec(codec, incoming)
            description = codec.parse(incoming)
        except RefusedError as refused:
            response = codec.refused(incoming, refused)
            await connection.send(response)
            return response.status, outcome
        outcome = _Outcome(model=description.model, stream=description.stream)
        model: Model | None = None
        if provider is not None and codec.names_model(incoming):
            served = self.vendors.model(provider, codec.name, description.model)
            if isinstance(served, Refused):
                return await self._refuse(connection, codec, incoming, served)
            model = served.model
        if model is not None:
            # What the vendor refuses for this model, as combinations no schema can say.
            found = refusal(
                codec.name,
                incoming.json or {},
                model,
                incoming.headers,
                vendor_signatures=self.accept_vendor_signatures,
            )
            if found is not None:
                response = codec.refuses(incoming, ErrorKind.INVALID_REQUEST, found)
                await connection.send(response)
                return response.status, outcome
        if self.partition_by_credential:
            description, outcome.dropped_thinking = _in_account(
                codec, incoming, description, account
            )
        try:
            resolved = resolve_directive(
                body=description.body_markers,
                path=routed.prefix,
                query=query,
                headers=headers,
                defaults=self.defaults,
            )
        except DirectiveError as exc:
            response = codec.refuses(incoming, ErrorKind.INVALID_REQUEST, str(exc))
            await connection.send(response)
            return response.status, outcome
        outcome.resolved = resolved
        directive = resolved.directive
        standing = (
            self._standing_in(provider, model, codec.name, incoming, description)
            if resolved.channel is None or resolved.channel is Channel.DEFAULTS
            else None
        )
        if standing is not None:
            # No directive of the request's own: the vendor's stand-in says what it is answered
            # with, under the keys the defaults table sets, and the log keeps the result where
            # it keeps a directive. The stand-in counts the whole input side from the prompt,
            # so a table that fixes one part of it fixes the side: nothing is counted then.
            keys = {**standing, **self.defaults} if self.defaults else standing
            if self.defaults and INPUT_SIDE & self.defaults.keys():
                keys.pop("cache", None)
            if self.defaults and self.defaults.get("blocks"):
                # The list is the whole content: the stand-in's own text and thinking go.
                del keys["text"], keys["thinking"]
            directive = parse_directive(keys, resolved.channel or Channel.BODY)
            if "tool_calls" in standing:
                # Only a shaped answer's keys say what is called: the request forced it.
                description = description.model_copy(update={"shaped": True})
            outcome.resolved = Resolved(directive, resolved.channel)
        failure = self.faults.should_fail(
            directive.fault,
            label=routed.label,
            fail_on=directive.fail_on,
            fail_times=directive.fail_times,
            tag=directive.tag,
        )
        if codec.takes_objects(description) and _sends_calls(directive, description, failure):
            problem = arguments_problem(directive)
            if problem is not None:
                blamed = channel_of(
                    problem.partition(".")[0], directive, resolved.channel, self.defaults
                )
                refusal_ = DirectiveError(problem, blamed)
                response = codec.refuses(incoming, ErrorKind.INVALID_REQUEST, str(refusal_))
                await connection.send(response)
                return response.status, outcome
        usage = None
        if _is_answered(failure):
            # The codec's state moves with the directive in hand, and the plan is built from
            # what it says the answer carries. A count of tokens writes nothing to the cache.
            try:
                description = codec.settle(description, directive)
            except RefusedError as refused:
                response = codec.refused(incoming, refused)
                await connection.send(response)
                return response.status, outcome
            usage = self._counted_usage(
                directive,
                description,
                routed.label,
                remember=description.operation != COUNT_OPERATION,
                account=account,
            )
        plan = build_plan(
            directive,
            description,
            channel=resolved.channel,
            failure=failure,
            usage=usage,
            answers=codec.answers,
        )
        try:
            status = await answer(
                plan,
                codec,
                connection,
                sleep=connection.sleep,
                limit_headers=codec.rate_limit_headers,
                usage_headers=codec.usage_headers,
                # The pace is for HTTP answers; a socket conversation has none.
                paced=not isinstance(connection, SocketConnection),
                failed=codec.failed,
            )
        except ClientLeftError:
            status, outcome.client_left = connection.status, True
        finally:
            await connection.close()
        outcome.usage = plan.usage if 0 < status < 400 and _is_metered(plan.request) else None
        answered = 200 <= status < 300 and plan.error is None
        if answered and plan.request.carries_answer and not codec.hides_body:
            outcome.answer = answer_of(plan)
        return status, outcome

    async def _refuse(
        self,
        connection: AsgiConnection,
        codec: Codec,
        request: IncomingRequest,
        refused: Refused,
    ) -> tuple[int, _Outcome]:
        """Answer a request that no declared provider answers, in the format of the protocol
        it was written in: a 404, or the protocol's own answer to a model it does not know."""
        response = (
            codec.model_not_found(request, refused.message)
            if refused.missing_model
            else codec.not_found(refused.message)
        )
        await connection.send(response)
        return response.status, _Outcome(model=refused.message if refused.missing_model else "")

    def _standing_in(
        self,
        provider: Provider | None,
        model: Model | None,
        protocol: str,
        request: IncomingRequest,
        description: RequestDescription,
    ) -> dict[str, Any] | None:
        """The keys a request with no directive of its own is answered with under a declared
        provider, as a test would write them: its usage counted from what it says, and the
        text that comes with it.

        None when no declared provider admitted the request, or when its usage is not counted
        in tokens from a prompt, as an embedding's is not: those keep the fixed default.
        """
        if provider is None or model is None or description.cache_style is None:
            return None
        return dict(
            stand_in(
                protocol,
                request.json or {},
                model,
                self.vendors.usage_for(provider, model),
                description,
                scripted=self.defaults or (),
            )
        )

    def _shape_keys(
        self, label: str, description: RequestDescription, shared: Shared
    ) -> dict[str, Any] | None:
        """The content a request of this label is answered with when it forces a shape and
        carries no directive, for a codec that answers it on its own, as a batch does its
        lines. None where the stand-in shapes nothing for it."""
        provider = self.vendors.named(label)
        if provider is None or description.shape is None:
            return None
        model = provider.model(description.model)
        if model is None and not provider.unknown_models:
            return None
        if not self.vendors.usage_for(provider, model).shaped:
            return None
        if not SCRIPTING.isdisjoint(self.defaults or ()):
            return None
        return shaped_keys(description.shape, shared)

    def _counted_usage(
        self,
        directive: Directive,
        description: RequestDescription,
        label: str,
        *,
        remember: bool = True,
        account: str = "",
    ) -> Usage | None:
        """The usage of a `cache: "auto"` directive, whose input side is counted from the
        prompt; None for every other directive. `remember` says whether the prompt is written
        to the cache as served."""
        if directive.cache is None or description.cache_style is None:
            return None
        served = self.prompt_cache.serve(
            label,
            description.prompt,
            description.cache_style,
            remember=remember,
            account=account,
        )
        return counted(
            directive,
            input_tokens=served.input_tokens,
            output_tokens=directive.output,
            cache_read_tokens=served.cache_read_tokens,
            cache_write_tokens=served.cache_write_tokens,
            request=description,
        )

    def route(
        self,
        method: str,
        path: str,
        headers: Sequence[tuple[str, str]] = (),
        raw_path: bytes | None = None,
    ) -> Routed | None:
        """The route a path names, with any prefix in front of it.

        When more than one route fits, the longer one wins; among those of one length the one
        with fewer path parameters, and among those the one with more literal characters.
        Routes that still tie are told apart by the method, and then by what their codecs say
        of the request's headers. A route that fits but takes another method is returned with
        `method_allowed` False.

        `raw_path` is the path as the client wrote it: its segments are matched decoded one
        by one, so an encoded `/` inside one stays there. Without it the decoded `path` is
        split.
        """
        segments = raw_segments(raw_path) if raw_path is not None else path_segments(path)
        best: Routed | None = None
        best_score = (-1, 0, 0)
        tied: list[Routed] = []
        for codec, route in self.routes:
            pattern = route.segments
            if not pattern or len(pattern) > len(segments):
                continue
            last = len(segments) - len(pattern)
            # A route with a rest parameter takes the longest suffix it fits, so that what is
            # in front of it is the label.
            starts = range(last + 1) if route.rest else (last,)
            for start in starts:
                params = route.matches(segments[start:])
                if params is None:
                    continue
                scored = (len(pattern), -route.parameters, route.literal)
                routed = Routed(codec, route, params, segments[:start], method == route.method)
                if scored > best_score:
                    best, best_score, tied = routed, scored, []
                elif scored == best_score and best is not None:
                    tied.append(routed)
                break
        if tied and best is not None:
            # Routes that tie are told apart by the method first, then by what the codecs say
            # of the headers: a claim beats no opinion and no opinion beats a denial. Neither
            # depends on the order the codecs were registered in.
            rank = {True: 0, None: 1, False: 2}
            return min(
                [best, *tied],
                key=lambda routed: (not routed.method_allowed, rank[routed.codec.claims(headers)]),
            )
        return best

    def allowed_methods(self, routed: Routed) -> list[str]:
        """Every method the matched route's path takes, in alphabetical order."""
        return sorted(
            {route.method for route in routed.codec.routes() if route.path == routed.route.path}
        )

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
                # The full table, with what tested it, is `python -m stuntllm.coverage`.
                "coverage": self._coverage,
            }
        elif method == "GET" and remainder == "requests":
            params = request.query_params
            limit = params.get("limit", "")
            entries = self.request_log(
                tag=params.get("tag"),
                label=params.get("label"),
                limit=int(limit) if limit.isdigit() else None,
            )
            body = {"requests": entries, "count": len(entries)}
        elif method == "POST" and remainder == "reset":
            self.reset()
            body = {"ok": True}
        else:
            await _reject(send, 404, f"No control endpoint for {method} {request.url.path}.")
            return
        await _send_bytes(send, 200, jsonio.encoded(body))

    @cached_property
    def _coverage(self) -> dict[str, int]:
        return coverage.build(self.codecs).summary()

    def request_log(
        self, *, tag: str | None = None, label: str | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """The request log, oldest first: narrowed to a tag or a label, and keeping the last
        `limit` entries when there is one, none when it is not positive.

        This is what `GET /stuntllm/requests` answers with, read without a request.
        """
        entries = self.recorder.entries(tag=tag, label=label)
        if limit is None:
            return entries
        return entries[-limit:] if limit > 0 else []

    def reset(self) -> None:
        """Forget every request received, every fault spent and every job and file kept."""
        self.recorder.reset()
        self.faults.reset()
        self.prompt_cache.reset()
        for codec in self.codecs:
            codec.reset()

    def _routes(self) -> list[str]:
        return sorted({f"{route.method} {route.path}" for _, route in self.routes})


def _in_account(
    codec: Codec, incoming: IncomingRequest, description: RequestDescription, account: str
) -> tuple[RequestDescription, int]:
    """The request as one account has it: a thinking block of the answer is signed as this
    account's, and the prompt lacks the replayed blocks of another's that it cannot read.
    Says how many those are. The answer's own signature still binds the request as sent,
    since a dropped block does not change the conversation."""
    changes: dict[str, Any] = {}
    if description.binding:
        maker = {"credential": account, "model": description.model}
        changes["binding"] = {**description.binding, **maker}
    body, dropped = without_foreign(description.protocol, incoming.json or {}, account)
    if dropped:
        read = codec.parse(replace(incoming, body=jsonio.dumps(body).encode()))
        changes["prompt"] = read.prompt
        logger.info(
            "account %s: dropped %d thinking block(s) made under another credential",
            account,
            dropped,
        )
    return description.model_copy(update=changes), dropped


def _sends_calls(
    directive: Directive, description: RequestDescription, failure: Failure | None
) -> bool:
    """Whether the answer carries tool calls: an error and a content filter leave them out,
    and `build_plan` is what says so; `hang` and `reset` answer nothing at all. Asked before
    anything moves for the request."""
    if failure is not None and failure.kind in (FaultKind.HANG, FaultKind.RESET):
        return False
    plan = build_plan(directive, description, failure=failure, usage=Usage())
    return any(isinstance(block, ToolCallBlock) for block in plan.blocks)


def _is_answered(failure: Failure | None) -> bool:
    """Whether the request gets an answer rather than an error.

    A prompt is served only by an answered request, so only an answered one can be cached.
    """
    if failure is None:
        return True
    kind = failure.kind
    return not isinstance(kind, ErrorKind) or kind is ErrorKind.CONTENT_FILTER


def _is_metered(request: RequestDescription) -> bool:
    """Whether an answer carries usage the request log keeps: tokens, or seconds of media."""
    return request.carries_tokens or request.seconds > 0


def _takes_reasoning_content(provider: Provider | None, incoming: IncomingRequest) -> bool:
    """Whether the model the body names has `supports_reasoning_content` set. The schema is
    checked before the model is admitted, so the flag is read ahead of both; a model the
    provider does not list has no flags."""
    named = (incoming.json or {}).get("model") if provider is not None else None
    if provider is None or not isinstance(named, str):
        return False
    model = provider.model(named)
    return model is not None and model.supports("reasoning_content")


def _check_spec(codec: Codec, incoming: IncomingRequest) -> None:
    """The wire body must be a request the vendor's own API would take.

    The codec's `spec_of` names the schema for the operation, and the first problem the
    schema finds becomes the refusal's message, in the vendor's words. A codec with no
    schema for an operation — or a body that is not an object, which `parse` refuses its
    own way — passes through unchecked.
    """
    check = codec.spec_of(incoming)
    if check is not None:
        body = incoming.json
        if isinstance(body, dict):
            refuse_spec(check(body))


def _incoming(
    routed: Routed,
    method: str,
    query: tuple[tuple[str, str], ...],
    headers: tuple[tuple[str, str], ...],
    body: bytes,
    session: object | None = None,
) -> IncomingRequest:
    """One routed request as its codec is given it."""
    return IncomingRequest(
        method=method,
        path=routed.route.path,
        operation=routed.route.operation,
        params=routed.params,
        query=query,
        headers=headers,
        body=body,
        session=session,
    )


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
    send: Send,
    status: int,
    body: bytes,
    headers: Sequence[tuple[str, str]] = (),
    ending: Callable[[], None] = _nothing,
) -> None:
    """A complete response written straight to the connection."""
    raw = [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers]
    declared = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
    ]
    await send({"type": "http.response.start", "status": status, "headers": [*raw, *declared]})
    # With the length declared, a client has the whole answer once it has the body.
    ending()
    await send({"type": "http.response.body", "body": body})


async def _reject(
    send: Send,
    status: int,
    message: str,
    *,
    routes: Sequence[str] = (),
    allow: str | None = None,
    close: bool = False,
    upgrade: bool = False,
    ending: Callable[[], None] = _nothing,
) -> int:
    """A request the server itself refuses: no codec is involved in these."""
    kind = "not_found" if status == 404 else "invalid_request"
    error: dict[str, Any] = {"message": message, "type": kind}
    if routes:
        error["routes"] = list(routes)
    headers: list[tuple[str, str]] = []
    if allow:
        headers.append(("allow", allow))
    if upgrade:
        headers.extend((("upgrade", "websocket"), ("connection", "upgrade")))
    if close:
        headers.append(("connection", "close"))
    await _send_bytes(send, status, jsonio.dumps({"error": error}).encode(), headers, ending)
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
