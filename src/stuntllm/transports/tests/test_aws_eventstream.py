"""transports.aws_eventstream: botocore, which ships only a decoder, decodes what we encode."""

import struct
from datetime import UTC, datetime
from uuid import UUID
from zlib import crc32

import pytest
from botocore.eventstream import ChecksumMismatch, EventStreamBuffer, EventStreamMessage

from stuntllm.transports import aws_eventstream as aws

PAYLOAD = b'{"bytes":"eyJ0eXBlIjoibWVzc2FnZV9zdGFydCJ9"}'


def decode(chunk: bytes) -> list[EventStreamMessage]:
    buffer = EventStreamBuffer()
    buffer.add_data(chunk)
    return list(buffer)


def feed(*chunks: bytes) -> list[EventStreamMessage]:
    buffer = EventStreamBuffer()
    messages = []
    for chunk in chunks:
        buffer.add_data(chunk)
        messages.extend(buffer)
    return messages


def test_botocore_decodes_a_message_with_its_headers_and_payload() -> None:
    (message,) = decode(aws.event("chunk", PAYLOAD))
    assert message.headers == {
        ":message-type": "event",
        ":event-type": "chunk",
        ":content-type": "application/json",
    }
    assert message.payload == PAYLOAD
    assert message.prelude.payload_length == len(PAYLOAD)


def test_a_frame_has_the_documented_layout() -> None:
    frame = aws.encode_message([(":event-type", "chunk"), ("n", "v")], b"payload")
    total_length, headers_length = struct.unpack(">II", frame[:8])
    assert total_length == len(frame) == 16 + headers_length + len(b"payload")
    prelude_crc = struct.unpack(">I", frame[8:12])[0]
    assert prelude_crc == crc32(frame[:8]) & 0xFFFFFFFF
    message_crc = struct.unpack(">I", frame[-4:])[0]
    assert message_crc == crc32(frame[8:-4], prelude_crc) & 0xFFFFFFFF
    assert frame[12 : 12 + headers_length].startswith(b"\x0b:event-type\x07\x00\x05chunk")


def test_an_exception_message_names_its_type() -> None:
    (message,) = decode(aws.exception("ThrottlingException", b'{"message":"too many"}'))
    assert message.headers[":message-type"] == "exception"
    assert message.headers[":exception-type"] == "ThrottlingException"
    assert message.payload == b'{"message":"too many"}'


def test_an_exception_is_what_botocore_turns_into_an_error_status() -> None:
    (message,) = decode(aws.exception("ThrottlingException", b"{}"))
    assert message.to_response_dict()["status_code"] == 400
    (event_message,) = decode(aws.event("chunk", b"{}"))
    assert event_message.to_response_dict()["status_code"] == 200


def test_every_header_value_type_round_trips() -> None:
    stamp = datetime(2026, 12, 10, 8, 30, 15, 250000, tzinfo=UTC)
    identifier = UUID("12345678-1234-5678-1234-567812345678")
    data: list[tuple[str, aws.HeaderValue]] = [
        ("true", True),
        ("false", False),
        ("zero", 0),
        ("negative", -1),
        ("big", 2**40),
        ("bytes", b"\x00\xffbytes"),
        ("text", "text"),
        ("unicode", "héllo ✓"),
        ("stamp", stamp),
        ("uuid", identifier),
    ]
    (message,) = decode(aws.encode_message(data))
    assert message.headers == {
        "true": True,
        "false": False,
        "zero": 0,
        "negative": -1,
        "big": 2**40,
        "bytes": b"\x00\xffbytes",
        "text": "text",
        "unicode": "héllo ✓",
        "stamp": int(stamp.timestamp() * 1000),
        "uuid": identifier.bytes,
    }


def test_header_values_are_written_in_their_documented_types() -> None:
    def header(name: str, value: aws.HeaderValue) -> bytes:
        return aws.encode_message([(name, value)])[12:-4]

    # name length, name, type byte, value
    assert header("b", True) == b"\x01b\x00"
    assert header("b", False) == b"\x01b\x01"
    assert header("i", 5) == b"\x01i\x05" + struct.pack(">q", 5)
    assert header("s", "ab") == b"\x01s\x07\x00\x02ab"
    assert header("y", b"ab") == b"\x01y\x06\x00\x02ab"
    assert header("u", UUID(int=1)) == b"\x01u\x09" + UUID(int=1).bytes
    assert header("t", datetime(1970, 1, 1, tzinfo=UTC)) == b"\x01t\x08" + b"\x00" * 8


def test_a_message_without_headers_or_payload() -> None:
    (message,) = decode(aws.encode_message([]))
    assert message.headers == {}
    assert message.payload == b""


def test_several_messages_in_one_chunk() -> None:
    stream = aws.event("a", b"1") + aws.event("b", b"22") + aws.event("c", b"333")
    messages = decode(stream)
    assert [message.headers[":event-type"] for message in messages] == ["a", "b", "c"]
    assert [message.payload for message in messages] == [b"1", b"22", b"333"]


def test_a_message_split_across_chunks_is_decoded_once_it_is_whole() -> None:
    stream = aws.event("a", b"1") + aws.event("b", b"22")
    one_byte_each = feed(*(stream[at : at + 1] for at in range(len(stream))))
    assert [message.headers[":event-type"] for message in one_byte_each] == ["a", "b"]
    half = len(aws.event("a", b"1"))
    assert len(feed(stream[: half + 3], stream[half + 3 :])) == 2
    assert feed(stream[: half - 1]) == []


def test_large_payloads_and_many_headers() -> None:
    payload = b"x" * 100_000
    headers = [(f"h{n}", "v") for n in range(200)]
    (message,) = decode(aws.encode_message(headers, payload))
    assert message.payload == payload
    assert len(message.headers) == 200


def test_a_corrupted_message_is_rejected_by_botocore() -> None:
    frame = bytearray(aws.event("chunk", PAYLOAD))
    frame[-6] ^= 0xFF  # a payload byte
    with pytest.raises(ChecksumMismatch):
        decode(bytes(frame))
    frame = bytearray(aws.event("chunk", PAYLOAD))
    frame[5] ^= 0xFF  # the headers length
    with pytest.raises(ChecksumMismatch):
        decode(bytes(frame))


def test_sizes_over_the_limits_are_refused() -> None:
    with pytest.raises(ValueError, match="headers"):
        aws.encode_message([("h", "v")] * 24_000)
    with pytest.raises(ValueError, match="65535"):
        aws.encode_message([("h", "v" * 65_536)])
    with pytest.raises(ValueError, match="payload"):
        aws.encode_message([], b"x" * (aws.MAX_PAYLOAD_LENGTH + 1))
    with pytest.raises(ValueError, match="header name"):
        aws.encode_message([("", "v")])
