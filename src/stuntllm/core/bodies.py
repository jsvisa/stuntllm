"""Reading the bodies that carry files: multipart forms, and binary data inline in JSON.

The request log keeps no byte of an uploaded or inline file. It keeps what the file is: its
size, its content type and, for an upload, its name. A prompt is read the same way for the
prompt cache, so a picture counts the same whatever its bytes.

A codec whose route takes an upload reads the form through the same reader, so a file comes
back byte for byte and is described to the log in the same terms everywhere.

This lives in `core`, although it is an encoding, because the request log reads bodies and
`core` may import nothing from below it.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from typing import Any, Final

BINARY_KEYS: Final[tuple[str, ...]] = ("data", "bytes", "file_data", "blob", "image")
"""The keys a provider puts one inline file under, in a JSON request."""

LIST_KEYS: Final[tuple[str, ...]] = ("images",)
"""The keys a provider puts a list of inline files under."""

TYPE_KEYS: Final[tuple[str, ...]] = (
    "mime_type",
    "mimeType",
    "media_type",
    "mime",
    "content_type",
    "contentType",
)
"""Beside the data, the keys that say what it is."""

TEXT_PREFIXES: Final[tuple[str, ...]] = (
    "text/",
    "application/json",
    "application/graphql",
    "application/x-ndjson",
    "application/xml",
    "application/x-www-form-urlencoded",
)
"""Content types read as text, by how they start."""

TEXT_SUFFIXES: Final[tuple[str, ...]] = ("+json", "+xml")
"""Content types read as text, by how they end: `application/vnd.api+json` and such."""

DEFAULT_TYPE = "application/octet-stream"
"""A file's type when neither the request nor its bytes say."""

MIN_INLINE = 32
"""A shorter string is left as it is, even under a binary key: a few bytes are not a file."""

_BY_EXTENSION: Final[dict[str, str]] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "aac": "audio/aac",
    "m4a": "audio/mp4",
    "mp4": "video/mp4",
    "webm": "video/webm",
    "pdf": "application/pdf",
}

_MAGICS: Final[tuple[tuple[bytes, int, str], ...]] = (
    (b"\x89PNG\r\n\x1a\n", 0, "image/png"),
    (b"\xff\xd8\xff", 0, "image/jpeg"),
    (b"GIF8", 0, "image/gif"),
    (b"%PDF", 0, "application/pdf"),
    (b"fLaC", 0, "audio/flac"),
    (b"ID3", 0, "audio/mpeg"),
    (b"OggS", 0, "audio/ogg"),
    (b"\x1aE\xdf\xa3", 0, "video/webm"),
)

_PARAMETER = r'{name}\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^;,\s]+))'


@dataclass(frozen=True)
class Upload:
    """One file of a multipart form: its bytes, and what its part says about them."""

    name: str
    data: bytes
    filename: str | None = None
    content_type: str | None = None

    def described(self) -> dict[str, Any]:
        """The file as the request log keeps it: its type and its size, never its bytes."""
        return describe(self.data, self.content_type, self.filename)


@dataclass(frozen=True)
class Form:
    """A read `multipart/form-data` body: its fields, then the files it carries."""

    fields: tuple[tuple[str, str], ...] = ()
    files: tuple[Upload, ...] = ()

    def value(self, name: str, default: str | None = None) -> str | None:
        """The last value of a field; a file under that name is not a value."""
        return next((value for key, value in reversed(self.fields) if key == name), default)

    def file(self, *names: str) -> Upload | None:
        """The last file uploaded under any of these names."""
        return next((upload for upload in reversed(self.files) if upload.name in names), None)


def describe(
    data: bytes, content_type: str | None = None, filename: str | None = None
) -> dict[str, Any]:
    """A file by what it is: its content type, its size, and its name when it has one.

    A type the request does not give, or gives as `application/octet-stream`, is read from
    the file's first bytes when they announce one.
    """
    kind = media_type_of(content_type)
    if not kind or kind == DEFAULT_TYPE:
        kind = sniff(data) or kind or DEFAULT_TYPE
    described: dict[str, Any] = {"content_type": kind, "size": len(data)}
    if filename is not None:
        described["filename"] = filename
    return described


def described(form: Form) -> dict[str, Any]:
    """A form as the request log keeps it: its fields, and its files by what they are."""
    grouped: dict[str, list[str]] = {}
    for key, value in form.fields:
        grouped.setdefault(key, []).append(value)
    fields = {key: values[0] if len(values) == 1 else values for key, values in grouped.items()}
    files: dict[str, list[dict[str, Any]]] = {}
    for upload in form.files:
        files.setdefault(upload.name, []).append(upload.described())
    body: dict[str, Any] = {}
    if fields:
        body["fields"] = fields
    if files:
        body["files"] = {
            key: items[0] if len(items) == 1 else items for key, items in files.items()
        }
    return body


# --- multipart ---


def boundary_of(content_type: str | None) -> str | None:
    """The boundary of a `multipart/form-data` content type; None when there is none."""
    if content_type is None:
        return None
    kind, _, parameters = content_type.partition(";")
    if kind.strip().lower() != "multipart/form-data":
        return None
    found = re.search(_PARAMETER.format(name="boundary"), parameters, re.IGNORECASE)
    if found is None:
        return None
    return _unquoted(found)


_LINE_ENDINGS: Final[tuple[bytes, ...]] = (b"\r\n", b"\n")

_END_OF_HEADERS: Final = re.compile(rb"\A(?:\r\n|\n)|(?:\r\n|\n)(?:\r\n|\n)")


def read_form(body: bytes, content_type: str | None) -> Form | None:
    """The form in a multipart body; None when the content type is not a multipart form.

    A part without a filename and without a type of its own is a field; any other is a file.

    The parts are read from the bytes as they are: a file comes back byte for byte, with the
    line ending in front of the next boundary left out and its own kept. The line endings may
    be line feeds alone, a boundary line may end in padding, and a part that starts with a
    blank line has no headers: it is kept as a field without a name.
    """
    boundary = boundary_of(content_type)
    if boundary is None:
        return None
    fields: list[tuple[str, str]] = []
    files: list[Upload] = []
    for piece in body.split(b"--" + boundary.encode("latin-1"))[1:]:
        if piece.startswith(b"--"):
            break
        rest = _after_line(_unpadded(piece))
        found = _END_OF_HEADERS.search(rest)
        if found is None:
            continue
        head, content = rest[: found.start()], _without_ending(rest[found.end() :])
        name, filename, part_type = _part_headers(head)
        if name is None:
            if head:
                continue
            fields.append(("", _text(content)))
            continue
        if filename is None and part_type is None:
            fields.append((name, _text(content)))
        else:
            files.append(Upload(name, content, filename, part_type))
    return Form(tuple(fields), tuple(files))


def _text(data: bytes) -> str:
    return data.decode("utf-8", "replace")


def _unpadded(piece: bytes) -> bytes:
    """A piece of the body split at a boundary, without the boundary line's padding."""
    return piece.lstrip(b" \t")


def _after_line(rest: bytes) -> bytes:
    """What follows a boundary line's line ending, which may be a line feed alone or missing."""
    for ending in _LINE_ENDINGS:
        if rest.startswith(ending):
            return rest[len(ending) :]
    return rest


def _without_ending(content: bytes) -> bytes:
    """A part's content without the line ending that belongs to the boundary after it."""
    for ending in _LINE_ENDINGS:
        if content.endswith(ending):
            return content[: -len(ending)]
    return content


def _part_headers(head: bytes) -> tuple[str | None, str | None, str | None]:
    """`(field name, filename, content type)` from a part's headers."""
    name: str | None = None
    filename: str | None = None
    part_type: str | None = None
    for line in re.split(r"\r\n|\n", head.decode("latin-1")):
        key, separator, value = line.partition(":")
        if not separator:
            continue
        if key.strip().lower() == "content-disposition":
            found = re.search(_PARAMETER.format(name="name"), value)
            if found is not None:
                name = _unquoted(found)
            found = re.search(_PARAMETER.format(name="filename"), value)
            if found is not None:
                filename = _unquoted(found)
        elif key.strip().lower() == "content-type":
            part_type = value.strip() or None
    return name, filename, part_type


def _unquoted(found: re.Match[str]) -> str:
    return (found.group(1) if found.group(1) is not None else found.group(2) or "").replace(
        '\\"', '"'
    )


# --- binary data, by what it is ---


def media_type_of(content_type: str | None) -> str:
    """The content type without its parameters."""
    return content_type.split(";", 1)[0].strip().lower() if content_type else ""


def is_text_type(content_type: str | None) -> bool:
    """Whether a body of this content type is read as text. No content type is text."""
    kind = media_type_of(content_type)
    return not kind or kind.startswith(TEXT_PREFIXES) or kind.endswith(TEXT_SUFFIXES)


def sniff(data: bytes) -> str | None:
    """The content type the first bytes of a file announce, or None when they announce none."""
    for magic, at, kind in _MAGICS:
        if data[at : at + len(magic)] == magic:
            return kind
    if data[:4] == b"RIFF" and len(data) >= 12:
        if data[8:12] == b"WEBP":
            return "image/webp"
        if data[8:12] == b"WAVE":
            return "audio/wav"
    if data[:1] == b"\xff" and data[1:2] in (b"\xf3", b"\xf7", b"\xfb"):
        return "audio/mpeg"
    if data[4:8] == b"ftyp":
        return "audio/mp4" if data[8:12] in (b"M4A ", b"M4B ") else "video/mp4"
    return None


def without_binary(value: Any) -> Any:
    """A JSON value with every inline file replaced by what it is: its type and its size.

    A `data:` URL is a file wherever it sits. A string is one too when it sits under a key
    that names binary data and reads as base64, and so is a byte array under one of those
    keys. Everything else is left as it is.
    """
    if isinstance(value, dict):
        hint = _hint_of(value)
        return {
            key: _without(item, hint if key in BINARY_KEYS or key in LIST_KEYS else None)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [without_binary(item) for item in value]
    return value


def _without(text: Any, inline: str | None) -> Any:
    """A string with the file it may carry replaced; anything else read further.

    A list under a key that holds files is a file when it is a byte array, and otherwise holds
    one file in each of its strings.
    """
    if isinstance(text, list) and inline is not None:
        packed = _byte_array(text)
        if packed is not None:
            return describe(packed, None if inline == DEFAULT_TYPE else inline)
        return [_without(piece, inline) for piece in text]
    if not isinstance(text, str):
        return without_binary(text)
    url = _data_url(text)
    if url is not None:
        return describe(url[1], url[0] or None)
    if inline is not None and len(text) >= MIN_INLINE and len(text) % 4 == 0:
        try:
            data = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            return text
        return describe(data, inline if inline != DEFAULT_TYPE else None)
    return text


def _byte_array(value: list[Any]) -> bytes | None:
    """The bytes of a list that is a byte array, else None.

    A byte array is whole numbers from 0 to 255, and enough of them to be a file: a short list
    of numbers is data, not something uploaded.
    """
    if len(value) < MIN_INLINE:
        return None
    if not all(
        isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 255 for item in value
    ):
        return None
    return bytes(value)


def _hint_of(owner: dict[str, Any]) -> str | None:
    """What an object says about the binary data it holds, before its bytes are looked at."""
    for key in TYPE_KEYS:
        declared = owner.get(key)
        if isinstance(declared, str) and declared:
            return declared
    declared = owner.get("format")
    if isinstance(declared, str):
        return _BY_EXTENSION.get(declared.lower().lstrip("."))
    return DEFAULT_TYPE


def _data_url(text: str) -> tuple[str, bytes] | None:
    """`(media type, bytes)` of a `data:` URL that carries base64; None for any other string."""
    header, comma, data = text.partition(",")
    if not text.startswith("data:") or not comma or not header.partition(";")[2].endswith("base64"):
        return None
    try:
        decoded = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return None
    return header[len("data:") :].partition(";")[0], decoded


__all__ = [
    "BINARY_KEYS",
    "DEFAULT_TYPE",
    "LIST_KEYS",
    "Form",
    "Upload",
    "boundary_of",
    "describe",
    "described",
    "is_text_type",
    "media_type_of",
    "read_form",
    "sniff",
    "without_binary",
]
