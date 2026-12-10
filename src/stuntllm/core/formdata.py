"""Reading a `multipart/form-data` body: what an upload sends.

A multipart body is a list of parts, each with headers of its own and then its bytes up to the
next boundary. Clients upload files this way, so the codecs that take an upload read one here,
and so does the request log, which keeps each uploaded file as its size and its content type
rather than as its content. This is in `core` for the same reason `jsonio` is: the log lives
here and reads the body, and `core` imports no other layer.

The parts are read from the bytes as they are. The line ending in front of a boundary belongs to
the boundary, so it is not part of the content; the content's own last line ending is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from email.message import Message
from email.parser import BytesHeaderParser
from email.policy import HTTP

FORM_DATA = "multipart/form-data"
"""The content type of a multipart body."""

OCTET_STREAM = "application/octet-stream"


@dataclass(frozen=True)
class Part:
    """One part of a multipart body: a field, or a file when it has a `filename`."""

    name: str
    data: bytes
    filename: str | None = None
    content_type: str | None = None

    @property
    def is_file(self) -> bool:
        """Whether the part came with a filename, which is how an upload marks a file."""
        return self.filename is not None

    @property
    def text(self) -> str:
        """The part's bytes as text, for a field."""
        return self.data.decode("utf-8", "replace")


def media_type(content_type: str | None) -> str:
    """The type of a `Content-Type` value, without its parameters and in lower case."""
    return (content_type or "").partition(";")[0].strip().lower()


def is_form(content_type: str | None) -> bool:
    """Whether a content type says the body is `multipart/form-data`."""
    return media_type(content_type) == FORM_DATA


def boundary_of(content_type: str | None) -> str | None:
    """The boundary a `multipart/form-data` content type names, or None."""
    if not is_form(content_type):
        return None
    header = Message()
    header["Content-Type"] = content_type or ""
    boundary = header.get_boundary()
    return boundary or None


def read(content_type: str | None, body: bytes) -> tuple[Part, ...]:
    """The parts of a multipart body, in order.

    A body that is not multipart, or whose type names no boundary, is a `ValueError`. A body
    that is cut short keeps the parts that are whole.
    """
    boundary = boundary_of(content_type)
    if boundary is None:
        raise ValueError("the content type is not multipart/form-data with a boundary")
    line = boundary.encode("latin-1")
    # A boundary line starts the body or follows a line ending, may end in padding, and ends
    # with a line ending or with the body. The closing one has two more dashes.
    delimiter = re.compile(rb"(?:\r\n|\n|^)--" + re.escape(line) + rb"(--)?[ \t]*(?:\r\n|\n|\Z)")
    marks = list(delimiter.finditer(body))
    parts: list[Part] = []
    for index, mark in enumerate(marks):
        if mark.group(1) is not None:
            break
        end = marks[index + 1].start() if index + 1 < len(marks) else len(body)
        parts.append(_part(body[mark.end() : end]))
    return tuple(parts)


def fields(parts: tuple[Part, ...]) -> dict[str, str]:
    """The text fields by name; when a name repeats, the last one wins."""
    return {part.name: part.text for part in parts if not part.is_file}


def named(parts: tuple[Part, ...], name: str) -> Part | None:
    """The first part called `name`."""
    return next((part for part in parts if part.name == name), None)


def _part(raw: bytes) -> Part:
    """One part's headers and content, split at the blank line after the headers. A part that
    starts with a blank line has no headers at all."""
    if raw.startswith(b"\r\n"):
        return Part(name="", data=raw[2:])
    if raw.startswith(b"\n"):
        return Part(name="", data=raw[1:])
    headers, separator, data = raw.partition(b"\r\n\r\n")
    if not separator:
        headers, separator, data = raw.partition(b"\n\n")
    if not separator:
        return Part(name="", data=raw)
    head: Message = BytesHeaderParser(policy=HTTP).parsebytes(headers)
    params = {
        key.lower(): value
        for key, value, *_ in (head.get_params(header="content-disposition") or [])
    }
    filename = params.get("filename")
    return Part(
        name=params.get("name", ""),
        data=data,
        filename=None if filename is None else filename,
        content_type=head.get_content_type() or OCTET_STREAM,
    )
