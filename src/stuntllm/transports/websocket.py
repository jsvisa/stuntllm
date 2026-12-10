"""WebSocket: JSON events as text messages on an ASGI connection.

The Realtime API and its like exchange events: each message is one JSON object, named by its
`type`. This is the framing with no protocol in it. `encode` and `decode` move one event across,
`Channel` is an open connection as a conversation sees it, and the close codes are the ones with
which a server ends a conversation.

A text message is an event. A binary one is a binary body like any other: the server hands it
to the codec as bytes and the request log keeps its size alone, never its content.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from stuntllm.core import jsonio

if TYPE_CHECKING:
    from starlette.types import Receive, Send

CLOSE_NORMAL = 1000
"""The conversation ended as intended."""
CLOSE_REFUSED = 1008
"""The server refuses the conversation: no codec serves that path on a socket."""
CLOSE_FAILED = 1011
"""The conversation ended because the server failed."""


def encode(event: Mapping[str, Any]) -> bytes:
    """One event as the text of a message."""
    return jsonio.dumps(event).encode()


def decode(data: bytes | str | None) -> dict[str, Any] | None:
    """The event in a message: a JSON object, or None when it is empty or anything else."""
    return jsonio.object_of(data or b"")


@dataclass(frozen=True)
class Message:
    """A message of the client as it came: its bytes, and whether it was a binary message."""

    body: bytes
    binary: bool


class Channel:
    """An ASGI WebSocket connection, as a conversation sees it."""

    def __init__(self, receive: Receive, send: Send) -> None:
        self.receive = receive
        self.send = send

    async def accept(self, subprotocol: str | None = None) -> None:
        """Complete the handshake."""
        message: dict[str, Any] = {"type": "websocket.accept"}
        if subprotocol:
            message["subprotocol"] = subprotocol
        await self.send(message)

    async def read(self) -> Message | None:
        """The next message as it came, or None when the client went away.

        A text message is not binary, whatever its content type; a binary one is, and the
        server logs it by its size alone. The message with which the server offers the
        connection is not one of the client's, so it is passed over.
        """
        while True:
            message = await self.receive()
            kind = message.get("type")
            if kind == "websocket.connect":
                continue
            if kind != "websocket.receive":
                return None
            text = message.get("text")
            if text is not None:
                return Message(str(text).encode(), binary=False)
            data = message.get("bytes")
            if data:
                return Message(bytes(data), binary=True)

    async def next(self) -> str | None:
        """The next message as text, or None when the client went away.

        A binary message is text with every byte that is not UTF-8 replaced.

        The message with which the server offers the connection is not one of the client's, so
        it is passed over.
        """
        message = await self.read()
        return None if message is None else message.body.decode("utf-8", "replace")

    async def write(self, text: str) -> None:
        """One message as text."""
        await self.send({"type": "websocket.send", "text": text})

    async def close(self, code: int = CLOSE_NORMAL) -> None:
        """End the conversation with a close frame."""
        await self.send({"type": "websocket.close", "code": code})
