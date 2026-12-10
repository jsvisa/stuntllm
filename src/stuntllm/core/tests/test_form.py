"""core.bodies: the parts of a multipart body, read from the bytes as they are.

A file an SDK uploads comes back byte for byte, whatever line endings the client writes and
whatever the file's bytes look like.
"""

import io

import httpx
import pytest

from stuntllm.core import bodies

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


def read_written(**parts: object) -> bodies.Form:
    content_type, body = written(**parts)
    found = bodies.read_form(body, content_type)
    assert found is not None
    return found


def read_hand_written(raw: bytes) -> bodies.Form:
    found = bodies.read_form(raw, TYPE)
    assert found is not None
    return found


def hand_written(*lines: str, boundary: str = BOUNDARY) -> bytes:
    return "".join(lines).format(b=boundary).encode()


def test_fields_and_a_file() -> None:
    form = read_written(purpose="batch", file=("batch.jsonl", b'{"a":1}\n', "application/jsonl"))
    assert form.fields == (("purpose", "batch"),)
    (file,) = form.files
    assert file.name == "file"
    assert (file.filename, file.content_type, file.data) == (
        "batch.jsonl",
        "application/jsonl",
        b'{"a":1}\n',
    )
    assert form.value("purpose") == "batch"
    assert form.file("file") is file
    assert form.file("nope") is None


def test_a_file_that_ends_with_a_line_break_keeps_it() -> None:
    """The line ending in front of a boundary belongs to the boundary; the content keeps its own."""
    for content in (b"line\n", b"line\r\n", b"line\r\n\r\n", b"line", b"", b"\r\n"):
        form = read_written(file=("f.bin", content, "application/octet-stream"))
        assert form.files[0].data == content, content


def test_binary_content_is_read_byte_for_byte() -> None:
    content = bytes(range(256)) * 4 + b"\r\n--" + BOUNDARY[:5].encode() + b"\r\n\r\n\x00\xff"
    form = read_written(file=("f.bin", content, "application/octet-stream"))
    assert form.files[0].data == content


def test_a_part_with_a_type_of_its_own_is_a_file_even_without_a_filename() -> None:
    """A part is a field only when nothing marks it as a file, neither a filename nor a type, so
    that nothing declared as a type is written to the request log as text."""
    form = read_written(file=(None, b"{}", "application/json"), prompt="a cat [[stuntllm:{}]]")
    assert form.fields == (("prompt", "a cat [[stuntllm:{}]]"),)
    (file,) = form.files
    assert (file.name, file.filename, file.content_type, file.data) == (
        "file",
        None,
        "application/json",
        b"{}",
    )
    note = hand_written(
        '--{b}\r\nContent-Disposition: form-data; name="note"\r\n\r\nhéllo wörld ✓\r\n--{b}--'
    )
    assert read_hand_written(note).value("note") == "héllo wörld ✓"


def test_the_last_field_of_a_name_wins() -> None:
    raw = hand_written(
        '--{b}\r\nContent-Disposition: form-data; name="a"\r\n\r\n1\r\n',
        '--{b}\r\nContent-Disposition: form-data; name="a"\r\n\r\n2\r\n',
        "--{b}--\r\n",
    )
    assert read_hand_written(raw).value("a") == "2"


def test_a_body_written_with_bare_line_feeds_is_read_too() -> None:
    raw = hand_written(
        '--{b}\nContent-Disposition: form-data; name="q"\n\nvalue\n',
        '--{b}\nContent-Disposition: form-data; name="f"; filename="x.txt"\n\nx\n',
        "--{b}--\n",
    )
    form = read_hand_written(raw)
    assert form.fields == (("q", "value"),)
    (file,) = form.files
    assert (file.name, file.filename, file.data) == ("f", "x.txt", b"x")


def test_a_preamble_and_transport_padding_are_not_content() -> None:
    raw = hand_written(
        "This is a preamble.\r\n--{b}\r\n",
        'Content-Disposition: form-data; name="a"\r\n\r\n1\r\n',
        "--{b}  \r\n",
        'Content-Disposition: form-data; name="b"\r\n\r\n2\r\n',
        "--{b}--\r\nThis is an epilogue.",
    )
    assert read_hand_written(raw).fields == (("a", "1"), ("b", "2"))


def test_a_body_cut_short_keeps_its_whole_parts() -> None:
    raw = hand_written(
        '--{b}\r\nContent-Disposition: form-data; name="a"\r\n\r\n1\r\n',
        '--{b}\r\nContent-Disposition: form-data; name="b"\r\n\r\n2',
    )
    assert read_hand_written(raw).fields == (("a", "1"), ("b", "2"))


def test_a_part_may_carry_no_headers() -> None:
    raw = hand_written("--{b}\r\n\r\nraw\r\n--{b}--")
    assert read_hand_written(raw).fields == (("", "raw"),)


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
    assert bodies.boundary_of(content_type) == boundary


def test_what_is_not_multipart_has_no_form() -> None:
    """The reader says there is no form; a codec that needs one refuses the request with the
    error of its own provider."""
    for content_type in ("application/json", "multipart/form-data", None):
        assert bodies.read_form(b"", content_type) is None
    assert bodies.media_type_of('application/json; charset="utf-8"') == "application/json"
