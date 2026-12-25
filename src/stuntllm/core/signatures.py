"""Thinking signatures: what the mock signs, and how it tells a replayed one apart.

A provider signs a thinking block, and checks the signature when the block comes back in a
later request. Two things make the check fail, and a gateway must tell them apart:

- the signature is not the provider's: its bytes were changed, or it is garbage, or the block's
  text was edited. That is "forged" (class B);
- the signature is genuine but was made for another prompt prefix: the `system`, the `tools` or
  the earlier `messages` differ from those the block was created with. That is "bound to a
  different conversation" (class A), and the client may ask for the block to be dropped instead.

A signature is `stuntllm1.<payload>.<tag>`. The payload is JSON: the hash of the block's text,
and the hashes of the prompt prefix the block was made under; with `partition_by_credential`
also the account that made it (`core.credentials`) and the model that did. The tag is an HMAC
of the payload under a fixed key, so any changed byte is a forgery. The key is public on
purpose: the mock only needs signatures that survive restarts and a replay, not secrecy.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from stuntllm.core import jsonio

SIGNATURE_PREFIX = "stuntllm1."
"""A thinking signature starts with this: it is the mock's own, not a provider's."""

_KEY = b"stuntllm-thinking-signature-v1"
FIELDS = ("tools", "system", "messages")
"""The parts of the prefix a block is bound to, in the order a mismatch is reported."""


MAKER = ("credential", "model")
"""What a signature also holds under `partition_by_credential`: who made the block."""


def _digest(value: object) -> str:
    return hashlib.sha256(jsonio.canonical(_unmarked(value)).encode()).hexdigest()[:16]


def _unmarked(value: Any) -> Any:
    """Without cache markers: they say what to cache, they are not prompt content."""
    if isinstance(value, Mapping):
        return {
            key: _unmarked(item)
            for key, item in value.items()
            if key != "cache_control" and key != "cachePoint"
        }
    if isinstance(value, list):
        return [
            _unmarked(item)
            for item in value
            if not (isinstance(item, Mapping) and set(item) == {"cachePoint"})
        ]
    return value


def prefix_of(protocol: str, body: Mapping[str, Any], upto: int | None = None) -> dict[str, str]:
    """The hashes of what a block made now is bound to: the tools, the system prompt and the
    messages before it (the first `upto` of them, or all)."""
    if protocol == "bedrock_converse":
        config = body.get("toolConfig")
        tools = config.get("tools") if isinstance(config, Mapping) else None
    else:
        tools = body.get("tools")
    messages = body.get("messages")
    earlier = messages if isinstance(messages, list) else []
    return {
        "tools": _digest(tools or []),
        "system": _digest(body.get("system") or []),
        "messages": _digest(earlier[:upto]),
    }


def _tag(payload: str) -> str:
    mac = hmac.new(_KEY, payload.encode(), hashlib.sha256).digest()[:12]
    return base64.urlsafe_b64encode(mac).decode().rstrip("=")


def sign(text: str, prefix: Mapping[str, str]) -> str:
    """The signature of a thinking block with `text`, made under `prefix`."""
    data = {"text": _digest(text), **{field: prefix.get(field, "") for field in FIELDS}}
    data.update({field: prefix[field] for field in MAKER if field in prefix})
    payload = base64.urlsafe_b64encode(jsonio.dumps(data).encode()).decode().rstrip("=")
    return f"{SIGNATURE_PREFIX}{payload}.{_tag(payload)}"


@dataclass(frozen=True)
class Verdict:
    """`forged` is class B; `differs` names the prefix part that is not the signed one."""

    forged: bool = False
    differs: str | None = None


def _payload(signature: str) -> dict[str, Any] | None:
    """What a signature the mock issued holds; None for any other."""
    body = signature[len(SIGNATURE_PREFIX) :]
    payload, _, tag = body.rpartition(".")
    if not signature.startswith(SIGNATURE_PREFIX) or not hmac.compare_digest(_tag(payload), tag):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except ValueError:  # bad base64, bad UTF-8 and bad JSON are all ValueErrors
        return None
    return data if isinstance(data, dict) else None


def maker_of(signature: str) -> tuple[str, str] | None:
    """The credential and the model a genuine signature was made with; None when it is not
    the mock's, or was made with no record of them."""
    data = _payload(signature)
    if data is None or not all(isinstance(data.get(field), str) for field in MAKER):
        return None
    return data["credential"], data["model"]


def check(signature: str, text: str, prefix: Mapping[str, str]) -> Verdict:
    """Whether `signature` is one the mock issued for a block with `text` under `prefix`."""
    data = _payload(signature)
    if data is None or data.get("text") != _digest(text):
        return Verdict(forged=True)
    for field in FIELDS:
        if data.get(field) != prefix.get(field):
            return Verdict(differs=field)
    return Verdict()
