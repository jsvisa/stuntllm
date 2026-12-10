"""transports.websocket: JSON events as text messages on an ASGI connection."""

import asyncio

from stuntllm.transports import websocket


def run(coro: object) -> object:
    return asyncio.run(coro)  # type: ignore[arg-type]


def test_an_event_is_json_text_and_back() -> None:
    frame = websocket.encode({"type": "response.done", "usage": {"input_tokens": 10}})
    assert frame == b'{"type":"response.done","usage":{"input_tokens":10}}'
    assert websocket.decode(frame) == {"type": "response.done", "usage": {"input_tokens": 10}}
    assert websocket.decode('{"type": "session.created", "text": "héllo ✓"}') == {
        "type": "session.created",
        "text": "héllo ✓",
    }


def test_what_is_no_event_is_none() -> None:
    assert websocket.decode(b"") is None
    assert websocket.decode(None) is None
    assert websocket.decode(b"not json") is None
    assert websocket.decode(b"[1, 2]") is None


def test_a_channel_accepts_writes_and_closes() -> None:
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    channel = websocket.Channel(receive, send)  # type: ignore[arg-type]
    run(channel.accept())
    run(channel.accept("realtime"))
    run(channel.write("one"))
    run(channel.close(websocket.CLOSE_REFUSED))
    assert sent == [
        {"type": "websocket.accept"},
        {"type": "websocket.accept", "subprotocol": "realtime"},
        {"type": "websocket.send", "text": "one"},
        {"type": "websocket.close", "code": 1008},
    ]
    assert (websocket.CLOSE_NORMAL, websocket.CLOSE_FAILED) == (1000, 1011)


def test_a_channel_reads_text_and_bytes_until_the_client_leaves() -> None:
    messages = iter(
        [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": "one"},
            {"type": "websocket.receive", "bytes": "twö ✓".encode()},
            {"type": "websocket.disconnect", "code": 1000},
        ]
    )

    async def receive() -> dict[str, object]:
        return next(messages)

    async def send(message: dict[str, object]) -> None:
        return None

    channel = websocket.Channel(receive, send)  # type: ignore[arg-type]
    assert run(channel.next()) == "one"
    assert run(channel.next()) == "twö ✓"
    assert run(channel.next()) is None


def test_a_channel_reads_a_message_as_it_came() -> None:
    """`read` gives a message's bytes and says whether it was binary; an empty binary message
    is passed over, as `next` always passed it over."""
    messages = iter(
        [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": "twö ✓"},
            {"type": "websocket.receive", "bytes": b"\xff\x00\xfe"},
            {"type": "websocket.receive", "bytes": b""},
            {"type": "websocket.disconnect", "code": 1000},
        ]
    )

    async def receive() -> dict[str, object]:
        return next(messages)

    async def send(message: dict[str, object]) -> None:
        return None

    channel = websocket.Channel(receive, send)  # type: ignore[arg-type]
    assert run(channel.read()) == websocket.Message("twö ✓".encode(), binary=False)
    assert run(channel.read()) == websocket.Message(b"\xff\x00\xfe", binary=True)
    assert run(channel.read()) is None
    # `next` reads the same messages as text, a binary one with its unknown bytes replaced.
    messages = iter(
        [
            {"type": "websocket.receive", "text": "one"},
            {"type": "websocket.receive", "bytes": b"\xff"},
            {"type": "websocket.disconnect", "code": 1000},
        ]
    )
    assert run(channel.next()) == "one"
    assert run(channel.next()) == "\ufffd"
    assert run(channel.next()) is None
