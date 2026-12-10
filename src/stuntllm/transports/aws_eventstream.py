"""The AWS event stream encoding: the binary framing of Bedrock's streaming responses.

A message is a prelude (the total length, the headers length and their CRC32), the headers,
the payload, and a CRC32 over everything from the prelude's CRC to the end of the payload.
`botocore` ships only a decoder, so the encoder lives here; its tests decode what it wrote
with `botocore`.

Bedrock uses string headers only. `:message-type` says whether a message is an `event`, an
`exception` or an `error`; `:event-type` names the event, `:exception-type` the exception, and
`:content-type` describes the payload.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from datetime import datetime
from typing import TypeAlias
from uuid import UUID
from zlib import crc32

MAX_HEADERS_LENGTH = 128 * 1024
MAX_PAYLOAD_LENGTH = 16 * 1024 * 1024

JSON = "application/json"

HeaderValue: TypeAlias = bool | int | bytes | str | datetime | UUID
"""How a header value is written, by Python type: a bool needs no bytes, an int is a 64-bit
integer, bytes a byte array, a str a UTF-8 string, a datetime a timestamp in milliseconds
since the epoch and a UUID its 16 bytes."""

_TRUE = 0
_FALSE = 1
_LONG = 5
_BYTE_ARRAY = 6
_STRING = 7
_TIMESTAMP = 8
_UUID = 9


def encode_message(headers: Sequence[tuple[str, HeaderValue]], payload: bytes = b"") -> bytes:
    """One message: its headers and payload in the event stream framing."""
    if len(payload) > MAX_PAYLOAD_LENGTH:
        raise ValueError(f"a message payload may hold at most {MAX_PAYLOAD_LENGTH} bytes")
    encoded = b"".join(_encode_header(name, value) for name, value in headers)
    if len(encoded) > MAX_HEADERS_LENGTH:
        raise ValueError(f"message headers may hold at most {MAX_HEADERS_LENGTH} bytes")
    total_length = 16 + len(encoded) + len(payload)
    prelude = struct.pack(">II", total_length, len(encoded))
    prelude_crc = crc32(prelude) & 0xFFFFFFFF
    message = prelude_crc.to_bytes(4, "big") + encoded + payload
    message_crc = crc32(message, prelude_crc) & 0xFFFFFFFF
    return prelude + message + message_crc.to_bytes(4, "big")


def event(event_type: str, payload: bytes) -> bytes:
    """An event message with a JSON payload."""
    return encode_message(
        [
            (":message-type", "event"),
            (":event-type", event_type),
            (":content-type", JSON),
        ],
        payload,
    )


def exception(exception_type: str, payload: bytes) -> bytes:
    """An exception message inside a stream, with a JSON payload."""
    return encode_message(
        [
            (":message-type", "exception"),
            (":exception-type", exception_type),
            (":content-type", JSON),
        ],
        payload,
    )


def _encode_header(name: str, value: HeaderValue) -> bytes:
    name_bytes = name.encode()
    if not 0 < len(name_bytes) < 256:
        raise ValueError("a header name is 1 to 255 bytes")
    return bytes([len(name_bytes)]) + name_bytes + _encode_value(value)


def _encode_value(value: HeaderValue) -> bytes:
    if value is True:
        return bytes([_TRUE])
    if value is False:
        return bytes([_FALSE])
    if isinstance(value, int):
        return bytes([_LONG]) + struct.pack(">q", value)
    if isinstance(value, bytes):
        return bytes([_BYTE_ARRAY]) + _length_prefixed(value)
    if isinstance(value, str):
        return bytes([_STRING]) + _length_prefixed(value.encode())
    if isinstance(value, datetime):
        milliseconds = int(value.timestamp() * 1000)
        return bytes([_TIMESTAMP]) + struct.pack(">q", milliseconds)
    return bytes([_UUID]) + value.bytes


def _length_prefixed(data: bytes) -> bytes:
    if len(data) > 0xFFFF:
        raise ValueError("a string or byte array header value may hold at most 65535 bytes")
    return struct.pack(">H", len(data)) + data
