"""core.formdata: the parts of a multipart body, read from the bytes as they are."""

import io

import httpx
import pytest

from stuntllm.core import formdata

BOUNDARY = "stuntllm-test-boundary"
TYPE = f"multipart/form-data; boundary={BOUNDARY}"


def written(**parts: object) -> tuple[str, bytes]:
    """The content type and the body of a multipart request as `httpx` writes one: a file is
    a `(filename, bytes, type)` tuple, anything else a field."""
    files = {}
    data = {}
    for name, value in parts.items():
        if isinstance(value, tuple):
            filename, content, content_type = value
            files[name] = (filename, io.BytesIO(content), content_type)
        else:
            data[name] = value
    request = httpx.Request("POST", "http://test/", data=data, files=files)
    return request.headers["content-type"], request.read()


def read_written(**parts: object) -> tuple[formdata.Part, ...]:
    content_type, body = written(**parts)
    return formdata.read(content_type, body)


def hand_written(*lines: str, boundary: str = BOUNDARY) -> bytes:
    return "".join(lines).format(b=boundary).encode()


def test_fields_and_a_file() -> None:
    parts = read_written(purpose="batch", file=("batch.jsonl", b'{"a":1}\n', "application/jsonl"))
    assert [(part.name, part.is_file) for part in parts] == [("purpose", False), ("file", True)]
    field, file = parts[0], parts[1]
    assert (field.text, field.filename, field.content_type) == ("batch", None, "text/plain")
    assert (file.filename, file.content_type, file.data) == (
        "batch.jsonl",
        "application/jsonl",
        b'{"a":1}\n',
    )
    assert formdata.fields(parts) == {"purpose": "batch"}
    assert formdata.named(parts, "file") is file
    assert formdata.named(parts, "nope") is None


def test_a_file_that_ends_with_a_line_break_keeps_it() -> None:
    """The line ending in front of a boundary belongs to the boundary; the content keeps its own."""
    for content in (b"line\n", b"line\r\n", b"line\r\n\r\n", b"line", b"", b"\r\n"):
        parts = read_written(file=("f.bin", content, "application/octet-stream"))
        assert parts[0].data == content, content


def test_binary_content_is_read_byte_for_byte() -> None:
    content = bytes(range(256)) * 4 + b"\r\n--" + BOUNDARY[:5].encode() + b"\r\n\r\n\x00\xff"
    parts = read_written(file=("f.bin", content, "application/octet-stream"))
    assert parts[0].data == content


def test_a_part_with_no_filename_is_a_field_even_when_it_has_a_type() -> None:
    parts = read_written(file=(None, b"{}", "application/json"), prompt="a cat [[stuntllm:{}]]")
    assert [part.is_file for part in parts] == [False, False]
    assert formdata.named(parts, "file").content_type == "application/json"  # type: ignore[union-attr]
    note = hand_written(
        '--{b}\r\nContent-Disposition: form-data; name="note"\r\n\r\nhéllo wörld ✓\r\n--{b}--'
    )
    assert formdata.read(TYPE, note)[0].text == "héllo wörld ✓"


def test_the_last_field_of_a_name_wins() -> None:
    raw = hand_written(
        '--{b}\r\nContent-Disposition: form-data; name="a"\r\n\r\n1\r\n',
        '--{b}\r\nContent-Disposition: form-data; name="a"\r\n\r\n2\r\n',
        "--{b}--\r\n",
    )
    assert formdata.fields(formdata.read(TYPE, raw)) == {"a": "2"}


def test_a_body_written_with_bare_line_feeds_is_read_too() -> None:
    raw = hand_written(
        '--{b}\nContent-Disposition: form-data; name="q"\n\nvalue\n',
        '--{b}\nContent-Disposition: form-data; name="f"; filename="x.txt"\n\nx\n',
        "--{b}--\n",
    )
    parts = formdata.read(TYPE, raw)
    assert [(part.name, part.filename, part.data) for part in parts] == [
        ("q", None, b"value"),
        ("f", "x.txt", b"x"),
    ]


def test_a_preamble_and_transport_padding_are_not_content() -> None:
    raw = hand_written(
        "This is a preamble.\r\n--{b}\r\n",
        'Content-Disposition: form-data; name="a"\r\n\r\n1\r\n',
        "--{b}  \r\n",
        'Content-Disposition: form-data; name="b"\r\n\r\n2\r\n',
        "--{b}--\r\nThis is an epilogue.",
    )
    assert formdata.fields(formdata.read(TYPE, raw)) == {"a": "1", "b": "2"}


def test_a_body_cut_short_keeps_its_whole_parts() -> None:
    raw = hand_written(
        '--{b}\r\nContent-Disposition: form-data; name="a"\r\n\r\n1\r\n',
        '--{b}\r\nContent-Disposition: form-data; name="b"\r\n\r\n2',
    )
    parts = formdata.read(TYPE, raw)
    assert [part.name for part in parts] == ["a", "b"]
    assert parts[1].data == b"2"


def test_a_part_may_carry_no_headers() -> None:
    raw = hand_written("--{b}\r\n\r\nraw\r\n--{b}--")
    assert formdata.read(TYPE, raw) == (formdata.Part(name="", data=b"raw"),)


@pytest.mark.parametrize(
    ("content_type", "boundary"),
    [
        (TYPE, BOUNDARY),
        (f'multipart/form-data; boundary="{BOUNDARY}"', BOUNDARY),
        (f"MULTIPART/FORM-DATA; charset=utf-8; boundary={BOUNDARY}", BOUNDARY),
        ("multipart/form-data", None),
        ("multipart/form-data; boundary=", None),
        ("application/json", None),
        (None, None),
    ],
)
def test_the_boundary_comes_from_the_content_type(
    content_type: str | None, boundary: str | None
) -> None:
    assert formdata.boundary_of(content_type) == boundary


def test_what_is_not_multipart_is_refused() -> None:
    for content_type in ("application/json", "multipart/form-data", None):
        with pytest.raises(ValueError, match="multipart"):
            formdata.read(content_type, b"")
    assert formdata.media_type('application/json; charset="utf-8"') == "application/json"
