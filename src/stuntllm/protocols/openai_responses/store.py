"""The Responses a client may still retrieve, delete or follow with `previous_response_id`."""

from __future__ import annotations

import threading
from collections import OrderedDict

MAX_STORED_RESPONSES = 1000
"""How many Responses are kept, over every label and account: the oldest goes first. The
vendor keeps one for 30 days (the SDK's `store` parameter); the mock keeps them in memory."""

Owner = tuple[str, str]
"""Whose a Response is: the label, and the account within it (`partition_by_credential`)."""


class ResponseStore:
    """Answered Responses as they were sent, each its owner's alone. Safe across threads."""

    def __init__(self) -> None:
        self._kept: OrderedDict[tuple[Owner, str], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._kept)

    def put(self, owner: Owner, response_id: str, body: bytes) -> None:
        with self._lock:
            self._kept[owner, response_id] = body
            while len(self._kept) > MAX_STORED_RESPONSES:
                self._kept.popitem(last=False)

    def get(self, owner: Owner, response_id: str) -> bytes | None:
        with self._lock:
            return self._kept.get((owner, response_id))

    def drop(self, owner: Owner, response_id: str) -> bool:
        """Forget a Response; False when there was none."""
        with self._lock:
            return self._kept.pop((owner, response_id), None) is not None

    def reset(self) -> None:
        with self._lock:
            self._kept.clear()
