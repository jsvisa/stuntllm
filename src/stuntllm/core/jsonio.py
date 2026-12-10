"""JSON as the providers send it and as their bodies are read."""

from __future__ import annotations

import json
from typing import Any


def dumps(value: object) -> str:
    """Compact JSON, with non-ASCII characters kept as they are."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def canonical(value: object) -> str:
    """Compact JSON with its keys sorted: the same value always reads the same."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def object_of(data: bytes | str) -> dict[str, Any] | None:
    """The JSON object in `data`, or None when it is empty or not a JSON object."""
    if not data:
        return None
    try:
        value = json.loads(data)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
