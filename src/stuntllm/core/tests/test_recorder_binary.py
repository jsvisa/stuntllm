"""core.recorder: a binary body is kept as its size and its content type, never its content."""

import io
import json

import httpx
import pytest

from stuntllm.core.recorder import Recorder, is_binary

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
    assert is_binary(content_type) is binary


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
        "content_type": "multipart/form-data",
        "parts": [
            {"name": "purpose", "value": "vision"},
            {"name": "image", "filename": "dot.png", "content_type": "image/png", "size": len(PNG)},
        ],
    }
    assert entry["body_bytes"] == len(body)
    assert "secret" not in json.dumps(entry)


def test_a_multipart_body_over_the_limit_is_its_size_and_its_type() -> None:
    body = multipart()
    recorder = Recorder(body_limit=8)
    entry = logged(recorder, [("Content-Type", "multipart/form-data; boundary=B")], body)
    assert entry["body"] == {"size": len(body), "content_type": "multipart/form-data"}
    assert (entry["truncated"], entry["body_bytes"]) == (False, len(body))


def test_a_multipart_body_that_cannot_be_read_is_any_other_binary_body() -> None:
    body = multipart()
    entry = logged(Recorder(), [("Content-Type", "multipart/form-data")], body)
    assert entry["body"] == {"size": len(body), "content_type": "multipart/form-data"}
    assert "secret" not in json.dumps(entry)


def test_a_binary_body_is_never_cut_into_text() -> None:
    recorder = Recorder(body_limit=4)
    entry = logged(recorder, [("Content-Type", "application/octet-stream")], b"\xff" * 100)
    assert entry["body"] == {"size": 100, "content_type": "application/octet-stream"}
    assert entry["truncated"] is False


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


def test_an_empty_binary_body_is_still_size_and_type() -> None:
    entry = logged(Recorder(), [("Content-Type", "video/mp4")], b"")
    assert (entry["body"], entry["body_bytes"]) == ({"size": 0, "content_type": "video/mp4"}, 0)


def test_what_httpx_writes_for_an_upload() -> None:
    """The bodies real clients send, through the recorder: nothing binary is kept."""
    for content, content_type in ((AUDIO, "audio/wav"), (PNG, "image/png")):
        request = httpx.Request(
            "POST", "http://test/", files={"file": ("x.bin", io.BytesIO(content), content_type)}
        )
        headers = [(k.decode(), v.decode()) for k, v in request.headers.raw]
        entry = logged(Recorder(), headers, request.read())
        assert "secret" not in json.dumps(entry), content_type
        assert entry["body"]["content_type"] == "multipart/form-data"
        assert entry["body"]["parts"][0] == {
            "name": "file",
            "filename": "x.bin",
            "content_type": content_type,
            "size": len(content),
        }
