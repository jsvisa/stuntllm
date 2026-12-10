"""The request log: every request the server received, without credentials.

The log lives in process memory and keeps the last `capacity` requests. A credential header is
never written to it: its value is replaced the moment the request is read, so no credential
value is ever held here, not even between a request's arrival and its answer.

A binary body, such as an uploaded file, is kept as its size and its content type, never as its
content.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from stuntllm.core import formdata
from stuntllm.core.directives import Resolved
from stuntllm.core.formdata import FORM_DATA, media_type
from stuntllm.core.usage import Usage

REDACTED = "<redacted>"
"""What the log keeps in place of a credential header's value."""

SECRET_PARTS = (
    "auth",
    "key",
    "token",
    "secret",
    "cookie",
    "signature",
    "credential",
    "session",
    "password",
    "jwt",
    "bearer",
)
"""A header whose name contains one of these carries a credential and is redacted."""

BODY_LIMIT = 256 * 1024
"""How many bytes of a request body the log keeps."""
CAPACITY = 1000
"""How many requests the log keeps."""

UNNAMED_BINARY_TYPE = "application/octet-stream"
"""The content type the log gives a binary body that carries none of its own: a binary message
of a WebSocket conversation."""


def is_credential_header(name: str) -> bool:
    """Whether a header's name says it carries a credential."""
    lowered = name.lower()
    return any(part in lowered for part in SECRET_PARTS)


def sanitize_headers(headers: Sequence[tuple[str, str]]) -> dict[str, str]:
    """The request headers as the log keeps them: a credential's value never, only
    that it was there."""
    kept: dict[str, str] = {}
    for name, value in headers:
        lowered = name.lower()
        kept[lowered] = REDACTED if is_credential_header(lowered) else value
    return kept


def utc_now() -> datetime:
    return datetime.now(UTC)


TEXTUAL_TYPES = frozenset(
    {
        "application/json",
        "application/graphql",
        "application/x-ndjson",
        "application/x-www-form-urlencoded",
    }
)
"""Content types whose body is text or JSON by definition, besides `text/*` and `*+json`."""


def is_binary(content_type: str | None) -> bool:
    """Whether a body of this content type is binary: the log keeps its size and its type,
    never its content.

    A type that says text or JSON keeps the content, and so does a missing one. Everything
    else is taken for an upload: an image, audio, a file, or the multipart body a file came in.
    """
    media = media_type(content_type)
    if not media:
        return False
    return not (media in TEXTUAL_TYPES or media.startswith("text/") or media.endswith("+json"))


def binary_body(content_type: str | None, body: bytes) -> dict[str, Any]:
    """What the log keeps of a binary body.

    A multipart body is read part by part: a field keeps its text, and a file only its name,
    its size and its content type. Any other binary body is its size and its content type.
    """
    media = media_type(content_type)
    if media == FORM_DATA:
        try:
            return {
                "content_type": media,
                "parts": [_kept(part) for part in formdata.read(content_type, body)],
            }
        except ValueError:
            pass  # Not a readable multipart body: it is kept like any other binary one.
    return {"size": len(body), "content_type": media}


def _kept(part: formdata.Part) -> dict[str, Any]:
    if part.is_file:
        return {
            "name": part.name,
            "filename": part.filename,
            "content_type": part.content_type,
            "size": len(part.data),
        }
    return {"name": part.name, "value": part.text}


def _binary_body(body: bytes, content_type: str | None, *, limit: int) -> dict[str, Any]:
    """A binary body for the log: its size and its type, and its parts when it is small
    enough to read and not cut."""
    summary = {"size": len(body), "content_type": media_type(content_type)}
    if len(body) <= limit:
        summary = binary_body(content_type, body)
    return {"body": summary, "body_bytes": len(body), "truncated": False}


def _content_type(headers: Sequence[tuple[str, str]]) -> str | None:
    for name, value in headers:
        if name.lower() == "content-type":
            return value
    return None


@dataclass(frozen=True)
class Arrival:
    """A request as the log knows it once the server has read it: not yet answered."""

    id: int
    received_at: datetime
    method: str
    path: str
    label: str
    protocol: str
    body_bytes: int
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    truncated: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "received": self.received_at.isoformat(timespec="milliseconds"),
            "method": self.method,
            "path": self.path,
            "label": self.label,
            "protocol": self.protocol,
            "headers": dict(self.headers),
            "body": self.body,
            "body_bytes": self.body_bytes,
            "truncated": self.truncated,
        }


class Recorder:
    """Every request received, oldest first."""

    def __init__(
        self,
        *,
        capacity: int = CAPACITY,
        body_limit: int = BODY_LIMIT,
        enabled: bool = True,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.capacity = capacity
        self.body_limit = body_limit
        self.enabled = enabled
        self._clock = clock
        self._entries: list[dict[str, Any]] = []
        self._next_id = 1
        self._lock = threading.Lock()

    def start(
        self,
        *,
        method: str,
        path: str,
        label: str,
        protocol: str,
        headers: Sequence[tuple[str, str]],
        body: bytes,
        binary: bool = False,
    ) -> Arrival:
        """Note a request's arrival. Credential headers are redacted here and never kept.

        `binary` says the body is a binary one whatever type the headers name, for a message
        that carries no content type of its own; its type is then unknown.
        """
        with self._lock:
            identifier = self._next_id
            self._next_id += 1
        return Arrival(
            id=identifier,
            received_at=self._clock(),
            method=method,
            path=path,
            label=label,
            protocol=protocol,
            headers=sanitize_headers(headers),
            **self._bounded_body(body, UNNAMED_BINARY_TYPE if binary else _content_type(headers)),
        )

    def finish(
        self,
        arrival: Arrival,
        *,
        model: str,
        stream: bool,
        resolved: Resolved,
        status: int,
        usage: Usage | None,
    ) -> None:
        """Put the request in the log, with what was asked and what was answered.

        `status` is 0 when the connection went away before an answer, and `usage` is None
        when nothing that carried usage was sent.
        """
        if not self.enabled:
            return
        duration = (self._clock() - arrival.received_at).total_seconds() * 1000
        entry = arrival.to_json()
        entry.update(
            {
                "model": model,
                "stream": stream,
                "tag": resolved.directive.tag,
                "channel": None if resolved.channel is None else resolved.channel.value,
                "directive": resolved.directive.to_json(),
                "status": status,
                "duration_ms": max(0, int(duration)),
                "usage": None if usage is None else usage.model_dump(),
            }
        )
        with self._lock:
            self._entries.append(entry)
            del self._entries[: max(0, len(self._entries) - self.capacity)]

    def entries(self, *, tag: str | None = None, label: str | None = None) -> list[dict[str, Any]]:
        """The log as JSON-ready dicts, optionally narrowed to a tag or a label."""
        with self._lock:
            return [dict(entry) for entry in self._entries if _matches(entry, tag=tag, label=label)]

    def reset(self) -> None:
        """Forget every request; numbering starts again at 1."""
        with self._lock:
            self._entries.clear()
            self._next_id = 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _bounded_body(self, body: bytes, content_type: str | None = None) -> dict[str, Any]:
        """The body as the log keeps it: size and type for a binary one, else parsed JSON when
        it is small enough, else text."""
        if is_binary(content_type):
            return _binary_body(body, content_type, limit=self.body_limit)
        if len(body) > self.body_limit:
            return {
                "body": body[: self.body_limit].decode("utf-8", "replace"),
                "body_bytes": len(body),
                "truncated": True,
            }
        kept: dict[str, Any] = {"body_bytes": len(body), "truncated": False}
        if body:
            try:
                kept["body"] = json.loads(body)
            except ValueError:
                kept["body"] = body.decode("utf-8", "replace")
        return kept


def _matches(entry: dict[str, Any], *, tag: str | None, label: str | None) -> bool:
    if tag is not None and entry.get("tag") != tag:
        return False
    return label is None or entry.get("label") == label
