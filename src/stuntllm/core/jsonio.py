"""JSON as the providers send it and as their bodies are read."""

from __future__ import annotations

import json
from typing import Any

from stuntllm.core import bodies


def dumps(value: object) -> str:
    """Compact JSON, with non-ASCII characters kept as they are."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def encoded(value: object) -> bytes:
    """`dumps` as bytes, whatever strings `value` holds.

    A lone surrogate, which a client may send as `\\ud800`, has no UTF-8 form: what holds one
    is written with every character escaped instead, and reads back the same.
    """
    try:
        return dumps(value).encode()
    except UnicodeEncodeError:
        return json.dumps(value, separators=(",", ":")).encode()


def canonical(value: object) -> str:
    """Compact JSON with its keys sorted: the same value always reads the same.

    An inline file is read as its type and its size, not its bytes, so a prompt that carries
    one counts the same whatever the file holds.
    """
    return json.dumps(
        bodies.without_binary(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def object_of(data: bytes | str) -> dict[str, Any] | None:
    """The JSON object in `data`, or None when it is empty or not a JSON object."""
    if not data:
        return None
    try:
        value = json.loads(data)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
