"""transports.sse: one frame, one JSON line, a name when the protocol uses one."""

from stuntllm.core import jsonio
from stuntllm.transports import sse


def split_frames(data: bytes) -> list[dict[str, str]]:
    """What a reader makes of the wire: one dict of field lines per frame."""
    blocks = data.decode().split("\n\n")
    return [dict(line.split(": ", 1) for line in block.split("\n")) for block in blocks if block]


def test_a_frame_without_a_name_is_one_data_line_and_a_blank_line() -> None:
    assert sse.frame({"a": 1, "b": "x"}) == b'data: {"a":1,"b":"x"}\n\n'


def test_a_frame_with_a_name_carries_the_event_line_first() -> None:
    frame = sse.named("message_start", {"type": "message_start"})
    assert frame == b'event: message_start\ndata: {"type":"message_start"}\n\n'
    assert sse.frame({"x": 1}, event="ping") == b'event: ping\ndata: {"x":1}\n\n'


def test_data_stays_on_one_line() -> None:
    """JSON escapes its control characters, so a newline in the data never splits a frame."""
    frame = sse.frame({"text": "line one\nline two\r\n\ttabbed"})
    assert frame.count(b"\n") == 2
    assert split_frames(frame) == [{"data": '{"text":"line one\\nline two\\r\\n\\ttabbed"}'}]


def test_non_ascii_characters_are_kept() -> None:
    assert jsonio.dumps({"text": "héllo wörld ✓"}) == '{"text":"héllo wörld ✓"}'
    assert sse.frame("日本語") == 'data: "日本語"\n\n'.encode()


def test_the_openai_stream_ends_with_done() -> None:
    assert sse.DONE == b"data: [DONE]\n\n"
    assert split_frames(sse.DONE) == [{"data": "[DONE]"}]


def test_frames_join_into_the_stream_a_reader_sees() -> None:
    stream = sse.stream_bytes([sse.frame({"n": 1}), sse.frame({"n": 2}), sse.DONE])
    assert split_frames(stream) == [{"data": '{"n":1}'}, {"data": '{"n":2}'}, {"data": "[DONE]"}]


def test_the_stream_headers() -> None:
    assert dict(sse.STREAM_HEADERS)["cache-control"] == "no-cache"
    assert sse.CONTENT_TYPE.startswith("text/event-stream")
