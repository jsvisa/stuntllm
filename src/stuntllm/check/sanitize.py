"""What of a real answer may be written down.

A recorded answer is compared by its shape, so by default no string of it is kept but the ones
that name its structure. Ids become placeholders that keep their prefix, times become 0, and an
error's message is dropped unless asked for, since a vendor writes account and organisation
names into it as free text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from stuntllm.probes.shapes import skeleton

VERSION = "1"
PLACEHOLDER = "placeholder"
REDACTED = "redacted"

STRUCTURAL = {"type", "object", "role", "finish_reason", "stop_reason", "code", "param", "name"}
"""Keys whose string says what a thing is."""

TIMES = {"created", "created_at"}
IDS = {"id", "system_fingerprint", "signature"}

HEADERS = re.compile(
    r"x-request-id|request-id|retry-after|openai-processing-ms|openai-version"
    r"|x-ratelimit-[a-z-]+|anthropic-ratelimit-[a-z-]+"
)
"""Response headers whose names, never their values, a recording lists."""

SECRETS = re.compile(
    r"(?i:bearer\s+\S+)"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|https?://\S+"
    r"|\b(?:sk|pk|rk|sess|org|proj|user|acct|key)[-_][A-Za-z0-9_*-]{3,}"
    r"|\b(?:chatcmpl|msg|req|call|toolu|resp|file|batch)[-_][A-Za-z0-9_-]{4,}"
    r"|\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9*]{20,}\b"
)


def redact(text: str, names: Sequence[str] = ()) -> str:
    """`text` without what looks like a credential, an id or an address, and without `names`."""
    for name in names:
        if name:
            text = re.sub(re.escape(name), REDACTED, text, flags=re.IGNORECASE)
    return SECRETS.sub(REDACTED, text)


def model_name(model: str, names: Sequence[str] = ()) -> str:
    """A model's id as a recording keeps it: a fine-tuned one carries its owner's name."""
    if model.startswith("ft:"):
        return ":".join([*model.split(":")[:2], REDACTED])
    return redact(model, names)


def body(value: Any, *, messages: bool = False, names: Sequence[str] = ()) -> Any:
    """A JSON value of an answer as it is written down. `messages` keeps error messages, with
    what `redact` finds taken out."""

    def walk(value: Any, key: str, in_error: bool) -> Any:
        if isinstance(value, dict):
            in_error = in_error or key == "error" or value.get("type") == "error"
            return {redact(k, names): walk(v, k, in_error) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(item, key, in_error) for item in value]
        if key in TIMES and isinstance(value, int | float):
            return type(value)(0)  # Responses' `created_at` is a float, and stays one.
        if not isinstance(value, str):
            return value
        if key in IDS or key.endswith("_id"):
            prefix = re.match(r"[A-Za-z]+[-_]", value)
            return (prefix[0] if prefix else "") + PLACEHOLDER
        if key in STRUCTURAL:
            return redact(value, names)
        if key == "message" and in_error and messages:
            return redact(value, names)
        return PLACEHOLDER

    return walk(value, "", False)


def stream(
    events: Sequence[tuple[str | None, Any]], *, messages: bool = False, names: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """A stream as a sample holds it: events of one shape in a row are written once, marked
    `repeats`."""
    written: list[dict[str, Any]] = []
    for event, data in events:
        if data != "[DONE]":
            data = body(data, messages=messages, names=names)
        last = written[-1] if written else None
        if last and last["event"] == event and skeleton(last["data"]) == skeleton(data):
            last["repeats"] = True
            continue
        written.append({"event": None if event is None else redact(event, names), "data": data})
    return written


def headers(names: Sequence[str]) -> list[str]:
    return sorted(name.lower() for name in names if HEADERS.fullmatch(name.lower()))
