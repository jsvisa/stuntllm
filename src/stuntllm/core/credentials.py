"""Whose a request is: a short hash of the API key it carries.

Used only with `partition_by_credential`, where each credential stands for an account. The
value itself is never kept: what is stored and logged is the start of its SHA-256.

A token that a client renews, such as a Google or Azure AD access token or an AWS session's
access key id, is a new credential each time it changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

NONE = "none"
"""The account of a request that carries no credential."""

KEY_HEADERS = ("x-api-key", "api-key", "x-goog-api-key")
"""Anthropic's, Azure OpenAI's and Google's key headers."""

SOCKET_KEY = "openai-insecure-api-key."
"""How a browser sends the key of a Realtime socket: as a subprotocol."""


def fingerprint(headers: Sequence[tuple[str, str]], query: Sequence[tuple[str, str]]) -> str:
    """The account of a request: a hash of its credential, or `NONE`. Names are lower-case."""
    value = _credential(dict(headers), dict(query))
    return hashlib.sha256(value.encode()).hexdigest()[:12] if value else NONE


def _credential(headers: dict[str, str], query: dict[str, str]) -> str:
    for name in KEY_HEADERS:
        if found := headers.get(name):
            return found
    scheme, _, rest = headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return rest.strip()
    if scheme.startswith("AWS4-") and "Credential=" in rest:
        # SigV4: the access key id, the first part of the credential's scope.
        return rest.split("Credential=", 1)[1].split("/", 1)[0]
    if scheme:
        return headers["authorization"]
    if found := query.get("key"):
        return found
    for protocol in headers.get("sec-websocket-protocol", "").split(","):
        if protocol.strip().startswith(SOCKET_KEY):
            return protocol.strip().removeprefix(SOCKET_KEY)
    return ""
