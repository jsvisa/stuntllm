"""core.recorder: a binary body is kept as its size and its content type, never its content."""

import io
import json

import httpx
import pytest

from stuntllm.core import bodies
from stuntllm.core.recorder import Recorder

PNG = b"\x89PNG-secret-bytes\r\n\x00\xff" * 20
AUDIO = b"RIFF-secret-audio" * 30


def logged(recorder: Recorder, headers: list[tuple[str, str]], body: bytes) -> dict:
    arrival = recorder.start(
        method="POST", path="/", label="", protocol="", headers=headers, body=body
    )
    return arrival.to_json()


def multipart(*, boundary: str = "B", content_type: str = "image/png") -> bytes:
    return (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\nvision\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="dot.png"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode()
        + PNG
        + f"\r\n--{boundary}--\r\n".encode()
    )


# --- what counts as binary ---


@pytest.mark.parametrize(
    ("content_type", "binary"),
    [
        ("image/png", True),
        ("audio/wav; charset=binary", True),
        ("video/mp4", True),
        ("application/octet-stream", True),
        ("application/pdf", True),
        ("multipart/form-data; boundary=B", True),
        ("application/json", False),
        ('application/json; charset="utf-8"', False),
        ("application/vnd.api+json", False),
        ("application/x-ndjson", False),
        ("application/x-www-form-urlencoded", False),
        ("text/plain; charset=utf-8", False),
        ("text/event-stream", False),
        (None, False),
        ("", False),
    ],
)
def test_which_content_types_are_binary(content_type: str | None, binary: bool) -> None:
    assert bodies.is_text_type(content_type) is not binary


def test_graphql_and_ndjson_are_read_as_text_however_the_log_keeps_them() -> None:
    """A request in either is a text a test wrote, such as a batch's lines: the log keeps it
    as text, cut at the limit, and not as a file of unknown content."""
    for content_type in ("application/graphql", "application/x-ndjson"):
        text = '{"query": "{ a b c }"}' * 20
        entry = logged(Recorder(), [("content-type", content_type)], text.encode())
        assert isinstance(entry["body"], str), content_type
        assert entry["body"].startswith('{"query"'), content_type
        assert entry["truncated"] is False


# --- binary bodies ---


def test_a_binary_body_is_its_size_and_its_type() -> None:
    entry = logged(Recorder(), [("Content-Type", "image/png")], PNG)
    assert entry["body"] == {"size": len(PNG), "content_type": "image/png"}
    assert (entry["body_bytes"], entry["truncated"]) == (len(PNG), False)
    assert "secret" not in json.dumps(entry)


def test_the_parameters_of_the_content_type_are_not_kept() -> None:
    entry = logged(Recorder(), [("content-type", "audio/wav; charset=binary")], AUDIO)
    assert entry["body"] == {"size": len(AUDIO), "content_type": "audio/wav"}


def test_a_multipart_body_keeps_its_fields_and_describes_its_files() -> None:
    body = multipart()
    entry = logged(Recorder(), [("Content-Type", "multipart/form-data; boundary=B")], body)
    assert entry["body"] == {
        "fields": {"purpose": "vision"},
        "files": {"image": {"filename": "dot.png", "content_type": "image/png", "size": len(PNG)}},
    }
    assert entry["body_bytes"] == len(body)
    assert "secret" not in json.dumps(entry)


def test_a_multipart_body_that_cannot_be_read_is_any_other_binary_body() -> None:
    body = multipart()
    entry = logged(Recorder(), [("Content-Type", "multipart/form-data")], body)
    assert entry["body"] == {"size": len(body), "content_type": "multipart/form-data"}
    assert "secret" not in json.dumps(entry)


def test_a_binary_body_is_never_cut_into_text() -> None:
    """A text body over the limit is cut and kept as text; a binary one is not read at all, so
    no part of a file is ever decoded into the log."""
    recorder = Recorder(body_limit=4)
    entry = logged(recorder, [("Content-Type", "application/octet-stream")], b"\xff" * 100)
    assert entry["body"] is None
    assert (entry["body_bytes"], entry["truncated"]) == (100, True)


# --- text and JSON bodies are kept as before ---


def test_a_json_body_is_parsed_and_a_text_body_kept() -> None:
    document = logged(Recorder(), [("Content-Type", "application/json")], b'{"a": 1}')
    assert document["body"] == {"a": 1}
    text = logged(Recorder(), [("Content-Type", "text/plain")], b"not json \xff")
    assert isinstance(text["body"], str)
    assert text["body"].startswith("not json")


def test_a_body_with_no_content_type_is_kept_as_it_always_was() -> None:
    entry = logged(Recorder(), [], b"not json \xff")
    assert isinstance(entry["body"], str)
    assert entry["body"].startswith("not json")


def test_what_httpx_writes_for_an_upload() -> None:
    """The bodies real clients send, through the recorder: nothing binary is kept."""
    for content, content_type in ((AUDIO, "audio/wav"), (PNG, "image/png")):
        request = httpx.Request(
            "POST", "http://test/", files={"file": ("x.bin", io.BytesIO(content), content_type)}
        )
        headers = [(k.decode(), v.decode()) for k, v in request.headers.raw]
        entry = logged(Recorder(), headers, request.read())
        assert "secret" not in json.dumps(entry), content_type
        upload = {"filename": "x.bin", "content_type": content_type, "size": len(content)}
        assert entry["body"] == {"files": {"file": upload}}
