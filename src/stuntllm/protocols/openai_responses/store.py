"""The Responses a client may still retrieve, delete or follow with `previous_response_id`."""

from __future__ import annotations

import threading
from collections import OrderedDict

MAX_STORED_RESPONSES = 1000
"""How many Responses are kept, over every label and account: the oldest goes first. The
vendor keeps one for 30 days (the SDK's `store` parameter); the mock keeps them in memory."""

MAX_STORED_BYTES = 64 * 1024 * 1024
"""How many bytes their bodies may take together: the oldest goes first here too. A Response
larger than this by itself is not kept."""

Owner = tuple[str, str]
"""Whose a Response is: the label, and the account within it (`partition_by_credential`)."""


class ResponseStore:
    """Answered Responses as they were sent, each its owner's alone. Safe across threads."""

    def __init__(self) -> None:
        self._kept: OrderedDict[tuple[Owner, str], bytes] = OrderedDict()
        self._lock = threading.Lock()
        self._size = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._kept)

    @property
    def size(self) -> int:
        """How many bytes the kept bodies take."""
        with self._lock:
            return self._size

    def put(self, owner: Owner, response_id: str, body: bytes) -> None:
        if len(body) > MAX_STORED_BYTES:
            return
        with self._lock:
            self._forget((owner, response_id))
            self._kept[owner, response_id] = body
            self._size += len(body)
            while len(self._kept) > MAX_STORED_RESPONSES or self._size > MAX_STORED_BYTES:
                self._forget(next(iter(self._kept)))

    def get(self, owner: Owner, response_id: str) -> bytes | None:
        with self._lock:
            return self._kept.get((owner, response_id))

    def drop(self, owner: Owner, response_id: str) -> bool:
        """Forget a Response; False when there was none."""
        with self._lock:
            return self._forget((owner, response_id))

    def reset(self) -> None:
        with self._lock:
            self._kept.clear()
            self._size = 0

    def _forget(self, key: tuple[Owner, str]) -> bool:
        """Take one entry out, with the lock held."""
        body = self._kept.pop(key, None)
        if body is None:
            return False
        self._size -= len(body)
        return True
