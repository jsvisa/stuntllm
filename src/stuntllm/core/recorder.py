"""The request log: every request the server received, without credentials.

The log lives in process memory and keeps the last `capacity` requests. A credential header is
never written to it: its value is replaced the moment the request is read, so no credential
value is ever held here, not even between a request's arrival and its answer.

A `log_file` has every entry appended to it as one JSON line, the same entry the log keeps,
so a session can be read after the in-memory log has moved on or the process has restarted.

When the server stands in for vendors (`standing_in`, which it sets), an entry also names the
provider that answered it and keeps the answer it sent: its text, its thinking, its tool calls
and why it stopped. A session can then be read after the fact, turn by turn, with the input
that grew, the cache fields and the reasoning beside what each turn was answered.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from stuntllm.core import bodies
from stuntllm.core.directives import Resolved
from stuntllm.core.usage import Usage

logger = logging.getLogger("stuntllm")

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
        log_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.capacity = capacity
        self.body_limit = body_limit
        self.enabled = enabled
        self._clock = clock
        self._entries: list[dict[str, Any]] = []
        self._next_id = 1
        self._lock = threading.Lock()
        self._sending: set[int] = set()
        self.log_file = os.fspath(log_file) if log_file is not None else None
        """Where every entry is appended as one JSON line; None keeps no file. The file is
        written whether or not the in-memory log is kept."""
        if self.log_file is not None:
            # Opened once here and closed at once, so that one that cannot be written is said
            # so where the log is made, and not by the first request.
            with open(self.log_file, "a", encoding="utf-8"):
                pass
        self.standing_in = False
        """Set by the server when the configuration declares providers: an entry then names
        the provider that answered it and keeps the answer it sent."""

    def sent(self, arrival: Arrival) -> None:
        """Note that a request's answer is on its way out, just before its last bytes.

        The entry is written once the answer is done, which is after a client can have read
        all of it. A log read from another thread waits for `pending` to be nothing, and so
        never misses that entry. Noting a request twice is noting it once.
        """
        with self._lock:
            self._sending.add(arrival.id)

    @property
    def pending(self) -> int:
        """How many requests have been noted with `sent` and are not in the log yet."""
        with self._lock:
            return len(self._sending)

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
        hidden: bool = False,
    ) -> Arrival:
        """Note a request's arrival. Credential headers are redacted here and never kept.

        `binary` says the body is a binary one whatever type the headers name, for a message
        that carries no content type of its own. Its type is then read from its bytes, and is
        `application/octet-stream` when they say none.

        `hidden` says the body carries credentials, as a token request's does: the log keeps
        its size and the type the headers name, and not one byte of it.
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
            **self._kept_body(body, headers, binary=binary, hidden=hidden),
        )

    def _kept_body(
        self, body: bytes, headers: Sequence[tuple[str, str]], *, binary: bool, hidden: bool
    ) -> dict[str, Any]:
        if not hidden:
            named = _content_type(headers)
            return self._bounded_body(body, bodies.DEFAULT_TYPE if binary else named)
        return {
            "body": {
                "size": len(body),
                "content_type": _content_type(headers) or bodies.DEFAULT_TYPE,
            },
            "body_bytes": len(body),
            "truncated": False,
        }

    def finish(
        self,
        arrival: Arrival,
        *,
        model: str,
        stream: bool,
        resolved: Resolved,
        status: int,
        usage: Usage | None,
        provider: str | None = None,
        answer: Mapping[str, Any] | None = None,
        dropped_thinking: int = 0,
        client_left: bool = False,
    ) -> None:
        """Put the request in the log, with what was asked and what was answered.

        `status` is 0 when the connection went away before an answer, and `usage` is None
        when nothing that carried usage was sent. `provider` is the name of the declared
        provider the request reached, or None under none, and `answer` what was sent: an
        entry carries both when the server stands in for vendors (`standing_in`).
        `dropped_thinking`, on an entry only when it is not 0, is how many replayed thinking
        blocks of another account were left out of the prompt. `client_left`, on an entry only
        when it is true, says the client closed the connection while the answer waited: `status`
        is then 0, or the status it had been given if the answer had started.
        """
        with self._lock:
            self._sending.discard(arrival.id)
        if not self.enabled and self.log_file is None:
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
                "usage": None if usage is None else usage.to_json(),
            }
        )
        if self.standing_in:
            entry["provider"] = provider
            entry["answer"] = answer
        if dropped_thinking:
            entry["dropped_thinking"] = dropped_thinking
        if client_left:
            entry["client_left"] = True
        if self.enabled:
            with self._lock:
                self._entries.append(entry)
                del self._entries[: max(0, len(self._entries) - self.capacity)]
        self._append(entry)

    def _append(self, entry: dict[str, Any]) -> None:
        """One entry as the last line of the file.

        Opened for each entry and closed after it, so that a file moved or emptied while the
        server runs is written where it is now. An entry that cannot be written is lost to the
        file, and said in the server's own log; the answer it belongs to was already sent.
        """
        if self.log_file is None:
            return
        try:
            with open(self.log_file, "a", encoding="utf-8") as target:
                target.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        except OSError as error:
            logger.warning(
                "the request log could not be appended to %s: %s",
                self.log_file,
                error.strerror or error,
            )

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
        """The body as the log keeps it, which is never a file's bytes.

        JSON is kept parsed, with an inline file replaced by its size and its type. A
        multipart form keeps its fields and its files by size and type, and a binary body
        keeps its size and its type only. Anything else is kept as text, cut at the limit.
        """
        if not is_text_type(content_type):
            return self._binary_body(body, content_type)
        if len(body) > self.body_limit:
            return {
                "body": body[: self.body_limit].decode("utf-8", "replace"),
                "body_bytes": len(body),
                "truncated": True,
            }
        kept: dict[str, Any] = {"body_bytes": len(body), "truncated": False}
        if body:
            try:
                kept["body"] = bodies.without_binary(json.loads(body))
            except ValueError:
                kept["body"] = body.decode("utf-8", "replace")
        return kept

    def _binary_body(self, body: bytes, content_type: str | None) -> dict[str, Any]:
        """A body that is not text: a form by its fields and its files, a file by what it is.

        Over the limit nothing of it is read but its size, and the entry says it was truncated.
        """
        if not body:
            return {"body_bytes": 0, "truncated": False}
        kept: dict[str, Any] = {"body_bytes": len(body), "truncated": False}
        if len(body) > self.body_limit:
            kept["truncated"] = True
        elif bodies.boundary_of(content_type) is not None:
            form = bodies.read_form(body, content_type)
            kept["body"] = bodies.described(form) if form is not None else None
        else:
            kept["body"] = bodies.describe(body, content_type)
        return kept


is_text_type = bodies.is_text_type


def _content_type(headers: Sequence[tuple[str, str]]) -> str | None:
    return next((value for name, value in headers if name.lower() == "content-type"), None)


def _matches(entry: dict[str, Any], *, tag: str | None, label: str | None) -> bool:
    if tag is not None and entry.get("tag") != tag:
        return False
    return label is None or entry.get("label") == label
