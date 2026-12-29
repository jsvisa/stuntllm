"""server: a WebSocket conversation is answered and logged request by request, with its faults."""

import json
import logging
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as socket_connect

from stuntllm.core.directives import strings_of
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import JobBoard
from stuntllm.core.plan import RequestDescription, ResponsePlan, pieces, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route
from stuntllm.server import build_app
from stuntllm.testing import Running
from stuntllm.transports import websocket

TIMEOUT = 5.0
"""Seconds a test waits for one message before it fails instead of hanging."""


class Room:
    """What one conversation remembers."""

    def __init__(self) -> None:
        self.id = token_hex()
        self.seen: list[str] = []


class SocketRequest(RequestDescription):
    room: object = None
    event: str = ""


class ChatCodec(Codec):
    """A codec whose route is a conversation.

    It opens with two events and answers each event with a stream: one event, the directive's
    text in deltas, and a last event, the way a Realtime API answers.
    """

    name = "chat"  # type: ignore[misc]

    def __init__(self) -> None:
        self.jobs = JobBoard()
        self.resets = 0
        self.rooms: list[Room] = []

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("GET", "/v1/socket", "socket", socket=True),
            Route("POST", "/v1/socket/jobs", "create"),
        )

    def open(self, request: IncomingRequest) -> object:
        room = Room()
        self.rooms.append(room)
        return room

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "create":
            self.jobs.create("thing")
            return RequestDescription(protocol=self.name, operation="create", carries_tokens=False)
        room = request.session
        if request.method == "GET":
            # The handshake: the room the codec opened is the one every event will use.
            return SocketRequest(
                protocol=self.name,
                operation="socket",
                stream=True,
                carries_tokens=False,
                room=room,
                event="handshake",
            )
        event = request.json
        if event is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "an event must be a JSON object")
        assert isinstance(room, Room)
        room.seen.append(str(event.get("type")))
        return SocketRequest(
            protocol=self.name,
            operation="socket",
            stream=True,
            model=str(event.get("model", "")),
            body_markers=(event.get("text"),),
            carries_tokens=False,  # this codec's answer reports no usage
            room=room,
            event=str(event.get("type", "")),
        )

    async def stream(self, plan: ResponsePlan) -> Any:  # type: ignore[override]
        assert isinstance(plan.request, SocketRequest)
        room = plan.request.room
        assert isinstance(room, Room)
        assert room in self.rooms
        if plan.request.event == "handshake":
            yield websocket.encode({"type": "room.created", "text": "hello", "id": room.id})
            yield websocket.encode({"type": "room.ready"})
            return
        yield websocket.encode({"type": "echo.created", "event": plan.request.event})
        text = "".join(strings_of(plan.directive.text))
        for piece in pieces(text, 4):
            yield websocket.encode({"type": "echo.delta", "delta": piece})
        yield websocket.encode({"type": "echo.done"})

    def stream_headers(self, plan: ResponsePlan) -> Any:  # type: ignore[override]
        return ()

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return websocket.encode({"type": "error", "error": {"type": kind.value, "after": after}})

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return Response(
            status=status or 400,
            body=websocket.encode(
                {"type": "error", "error": {"type": kind.value, "message": message}}
            ),
        )

    def encode(self, plan: ResponsePlan) -> Response:
        return Response(status=200, body=b'{"type":"done"}')

    def reset(self) -> None:
        self.resets += 1
        self.jobs.reset()


def connect(running: Running, path: str = "/v1/socket", **options: Any) -> ClientConnection:
    return socket_connect(f"ws://127.0.0.1:{running.port}{path}", proxy=None, **options)


def read(socket: ClientConnection, count: int) -> list[dict[str, Any]]:
    """The next `count` events, each within the timeout."""
    return [json.loads(socket.recv(timeout=TIMEOUT)) for _ in range(count)]


def drain(socket: ClientConnection) -> list[dict[str, Any]]:
    """Every event until the server closes the socket, which it must."""
    seen: list[dict[str, Any]] = []
    try:
        while True:
            seen.append(json.loads(socket.recv(timeout=TIMEOUT)))
    except ConnectionClosed:
        return seen


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def say(socket: ClientConnection, text: str = "", **event: Any) -> None:
    socket.send(json.dumps({"type": "say", "text": text, **event}))


def log_of(running: Running) -> list[dict[str, Any]]:
    with httpx.Client(base_url=running.url, timeout=10) as client:
        return client.get("/stuntllm/requests").json()["requests"]


@pytest.fixture
def chat() -> Iterator[tuple[Running, ChatCodec]]:
    codec = ChatCodec()
    running = Running(build_app([codec], access_log=False))
    try:
        yield running, codec
    finally:
        running.stop()


# --- the handshake ---


def test_over_http_a_socket_route_asks_for_an_upgrade(chat: tuple[Running, ChatCodec]) -> None:
    running, _ = chat
    with httpx.Client(base_url=running.url, timeout=10) as client:
        response = client.get("/v1/socket")
        assert client.post("/v1/socket").status_code == 405
        assert [entry["status"] for entry in log_of(running)] == [426, 405]
    assert response.status_code == 426
    assert response.headers["upgrade"] == "websocket"
    assert response.headers["connection"] == "upgrade"


def test_a_socket_to_a_route_that_is_not_one_is_refused(chat: tuple[Running, ChatCodec]) -> None:
    running, codec = chat
    with pytest.raises(InvalidStatus):
        connect(running, "/v1/socket/jobs")
    with pytest.raises(InvalidStatus):
        connect(running, "/v1/nope")
    assert codec.rooms == []


def test_a_handshake_may_offer_a_subprotocol(chat: tuple[Running, ChatCodec]) -> None:
    running, _ = chat
    with connect(running, subprotocols=["realtime", "other"]) as socket:
        assert socket.subprotocol == "realtime"
        assert read(socket, 2)[1] == {"type": "room.ready"}


# --- one conversation ---


def test_a_conversation_opens_and_answers_each_event(chat: tuple[Running, ChatCodec]) -> None:
    running, codec = chat
    with connect(running) as socket:
        opening = read(socket, 2)
        assert opening[1] == {"type": "room.ready"}
        assert opening[0] == {"type": "room.created", "text": "hello", "id": codec.rooms[0].id}
        say(socket, marker(text="hello"))
        say(socket, marker(text="again"), model="room-1")
        assert read(socket, 4) == [
            {"type": "echo.created", "event": "say"},
            {"type": "echo.delta", "delta": "hell"},
            {"type": "echo.delta", "delta": "o"},
            {"type": "echo.done"},
        ]
        assert read(socket, 4) == [
            {"type": "echo.created", "event": "say"},
            {"type": "echo.delta", "delta": "agai"},
            {"type": "echo.delta", "delta": "n"},
            {"type": "echo.done"},
        ]
    assert codec.rooms[0].seen == ["say", "say"]
    assert len(codec.rooms) == 1


def test_the_handshake_and_each_event_are_logged(chat: tuple[Running, ChatCodec]) -> None:
    running, _ = chat
    with connect(running, "/label-1/v1/socket") as socket:
        read(socket, 2)
        say(socket, marker(text="hello"))
        read(socket, 4)
        say(socket, marker(text="again"), model="room-1")
        read(socket, 4)
    log = log_of(running)
    assert [
        (entry["method"], entry["status"], entry["stream"], entry["label"]) for entry in log
    ] == [
        ("GET", 101, True, "label-1"),
        ("WS", 200, True, "label-1"),
        ("WS", 200, True, "label-1"),
    ]
    assert (log[0]["protocol"], log[0]["body"], log[0]["usage"]) == ("chat", None, None)
    assert (log[1]["body"], log[1]["model"], log[1]["usage"]) == (
        {"type": "say", "text": marker(text="hello")},
        "",
        None,
    )
    assert (log[1]["channel"], log[1]["directive"]["text"]) == ("body", "hello")
    assert (log[2]["model"], log[2]["directive"]["text"]) == ("room-1", "again")
    assert all(entry["headers"]["host"].startswith("127.0.0.1") for entry in log)


def test_a_binary_message_is_logged_by_its_size_and_its_type(
    chat: tuple[Running, ChatCodec],
) -> None:
    """A binary message is a binary body, whatever it holds: the log keeps its size and the
    type that says it is binary, never its bytes nor a text made of them. The codec answers it
    as it answers what the message holds."""
    running, _ = chat
    noise = bytes(range(256)) * 6
    held = json.dumps({"type": "say", "text": marker(text="hello")}).encode()
    with connect(running) as socket:
        read(socket, 2)
        socket.send(noise)
        assert read(socket, 1)[0]["error"]["message"] == "an event must be a JSON object"
        # A binary message that holds an event is answered, and logged the same way.
        socket.send(held)
        read(socket, 4)
        # A text message is still logged as what it says.
        say(socket, marker(text="again"))
        read(socket, 4)
    log = log_of(running)[1:]

    def kept(size: int) -> dict[str, Any]:
        return {"size": size, "content_type": "application/octet-stream"}

    assert [(entry["body"], entry["status"]) for entry in log] == [
        (kept(len(noise)), 400),
        (kept(len(held)), 200),
        ({"type": "say", "text": marker(text="again")}, 200),
    ]
    assert log[1]["directive"]["text"] == "hello"
    # A message carries no content type of its own: what is logged of the headers is the
    # handshake's, as it was sent, whatever came after it.
    assert log[0]["headers"] == log[1]["headers"] == log[2]["headers"]
    assert "content-type" not in log[0]["headers"]


def test_the_directive_comes_from_the_event_then_the_url_then_the_handshake_header(
    chat: tuple[Running, ChatCodec],
) -> None:
    running, _ = chat
    with connect(running, additional_headers={"x-stuntllm": "text=from the header"}) as socket:
        read(socket, 2)
        say(socket)
        assert [event["delta"] for event in read(socket, 6)[1:5]] == ["from", " the", " hea", "der"]
        # A marker in the event wins over the header.
        say(socket, f"hi {marker(text='from the body')}")
        assert [event["delta"] for event in read(socket, 6)[1:5]] == [
            "from",
            " the",
            " bod",
            "y",
        ]
    with connect(running, "/v1/socket?stuntllm=text%3Dfrom%20the%20query") as socket:
        read(socket, 2)
        say(socket)
        assert [event["delta"] for event in read(socket, 5)[1:4]] == ["from", " the", " que"]
    with connect(running, "/label-1/stuntllm=text=via%20path/v1/socket") as socket:
        read(socket, 2)
        say(socket)
        assert [event["delta"] for event in read(socket, 4)[1:3]] == ["via ", "path"]
    assert log_of(running)[-2]["label"] == "label-1"


# --- errors and faults ---


def test_an_error_event_answers_a_bad_directive_and_an_unknown_event(
    chat: tuple[Running, ChatCodec],
) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(input=-1))
        error = read(socket, 1)[0]
        assert error["type"] == "error"
        assert "input" in error["error"]["message"]
        socket.send("not json")
        assert read(socket, 1)[0]["error"]["message"] == "an event must be a JSON object"
        say(socket, marker(fault="429"))
        assert read(socket, 1)[0]["error"]["type"] == "rate_limit"
        # The conversation goes on after an error.
        say(socket, "fine")
        assert read(socket, 3)[-1] == {"type": "echo.done"}
    assert [entry["status"] for entry in log_of(running)] == [101, 400, 400, 429, 200]


def test_the_handshake_can_fail_or_be_made_to_hang(chat: tuple[Running, ChatCodec]) -> None:
    running, _ = chat
    with connect(running, "/v1/socket?stuntllm=fault%3D429") as socket:
        assert read(socket, 1)[0]["error"]["type"] == "rate_limit"
    with (
        pytest.raises(ConnectionClosed),
        connect(running, "/v1/socket?stuntllm=fault%3Dhang%3Bdelay_ms%3D100") as socket,
    ):
        socket.recv(timeout=TIMEOUT)
    with connect(running, "/v1/socket?stuntllm=input%3D-1") as socket:
        error = read(socket, 1)[0]
        assert "url channel" in error["error"]["message"]
    assert [entry["status"] for entry in log_of(running)] == [429, 0, 400]


def test_cut_closes_the_socket_in_the_middle_of_an_answer(chat: tuple[Running, ChatCodec]) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(text="abcdefgh", fault="cut"))
        assert drain(socket) == [
            {"type": "echo.created", "event": "say"},
            {"type": "echo.delta", "delta": "abcd"},
        ]
    assert log_of(running)[1]["status"] == 200


def test_truncate_leaves_the_answer_unended_and_the_socket_open(
    chat: tuple[Running, ChatCodec],
) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(text="abcdefgh", fault="truncate"))
        assert read(socket, 2) == [
            {"type": "echo.created", "event": "say"},
            {"type": "echo.delta", "delta": "abcd"},
        ]
        # The next answer comes on the same socket, and nothing ended the first.
        say(socket, marker(text="ijkl"))
        assert read(socket, 1) == [{"type": "echo.created", "event": "say"}]


def test_hang_never_answers_and_reset_goes_before_anything(
    chat: tuple[Running, ChatCodec],
) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(fault="hang", delay_ms=100))
        with pytest.raises(ConnectionClosed):
            socket.recv(timeout=TIMEOUT)
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(fault="reset"))
        with pytest.raises(ConnectionClosed):
            socket.recv(timeout=TIMEOUT)
    assert [entry["status"] for entry in log_of(running)] == [101, 0, 101, 0]


def test_midstream_turns_the_answer_into_the_codecs_error_event(
    chat: tuple[Running, ChatCodec],
) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(text="abcdefgh", fault="midstream"))
        assert read(socket, 3) == [
            {"type": "echo.created", "event": "say"},
            {"type": "echo.delta", "delta": "abcd"},
            {"type": "error", "error": {"type": "overloaded", "after": 2}},
        ]
        # The socket is still there.
        say(socket, "fine")
        assert read(socket, 3)[-1] == {"type": "echo.done"}


def test_slow_delays_the_answer(chat: tuple[Running, ChatCodec]) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        sent = time.monotonic()
        say(socket, marker(fault="slow", delay_ms=200))
        socket.recv(timeout=TIMEOUT)
        assert time.monotonic() - sent >= 0.15
        read(socket, 2)


def test_the_pace_keys_do_not_touch_a_socket_conversation(
    chat: tuple[Running, ChatCodec],
) -> None:
    running, _ = chat
    with connect(running) as socket:
        read(socket, 2)
        say(socket, marker(text="abcdefgh", ttft_ms=60_000, chunk_ms=60_000))
        assert read(socket, 4)[-1] == {"type": "echo.done"}
        # A wait reads nothing of the client's: the next event is still answered.
        say(socket, marker(fault="slow", delay_ms=100))
        say(socket, "after")
        assert [read(socket, 3)[0]["type"] for _ in range(2)] == ["echo.created"] * 2


# --- the control endpoints ---


def test_reset_reaches_the_codecs_and_their_jobs(chat: tuple[Running, ChatCodec]) -> None:
    running, codec = chat
    with httpx.Client(base_url=running.url, timeout=10) as client:
        assert client.post("/v1/socket/jobs").status_code == 200
    assert len(codec.jobs) == 1
    with httpx.Client(base_url=running.url, timeout=10) as client:
        assert client.post("/stuntllm/reset").json() == {"ok": True}
        assert client.get("/stuntllm/requests").json()["count"] == 0
    assert (len(codec.jobs), codec.resets) == (0, 1)


def test_socket_faults_leave_no_error_in_the_servers_log(
    chat: tuple[Running, ChatCodec],
) -> None:
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collect(level=logging.WARNING)
    names = ("uvicorn.error", "uvicorn.access", "stuntllm")
    for name in names:
        logging.getLogger(name).addHandler(handler)
    running, _ = chat
    try:
        with (
            pytest.raises(ConnectionClosed),
            connect(running, "/v1/socket?stuntllm=fault%3Dhang%3Bdelay_ms%3D50") as socket,
        ):
            socket.recv(timeout=TIMEOUT)
        for fault in ("cut", "hang", "reset"):
            with connect(running) as socket:
                read(socket, 2)
                say(socket, marker(text="abcdefgh", fault=fault, delay_ms=50))
                drain(socket)
    finally:
        for name in names:
            logging.getLogger(name).removeHandler(handler)
    assert [record.getMessage() for record in records] == []
