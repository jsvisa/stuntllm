"""Rate-limit response headers: what a provider says about its limits, set by a test.

A provider reports its limits in response headers under its own names (`x-ratelimit-remaining-
requests` at OpenAI, `anthropic-ratelimit-requests-remaining` at Anthropic). A directive says
what they carry by what they limit, so the same directive means the same on every protocol,
and each codec lists the names of its own headers: `core` then puts the values in place.

A codec sends its rate-limit headers whether or not a test sets them: their values are fixed
placeholders until then.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from pydantic import BaseModel, StrictInt, StrictStr

from stuntllm.core import models

Value = StrictStr | StrictInt
"""What a limit is reported as: a count, or the provider's own text for it (`6m0s`)."""

RESOURCES: Final[tuple[str, ...]] = (
    "requests",
    "tokens",
    "input_tokens",
    "output_tokens",
    "images",
)
"""What a provider limits: whole requests, tokens, one side's tokens, or images."""

FIELDS: Final[tuple[str, ...]] = ("limit", "remaining", "reset")


class Quota(BaseModel):
    """The three values a limit is reported in: what is allowed, what is left, when it resets."""

    model_config = models.STRICT

    limit: Value | None = None
    remaining: Value | None = None
    reset: Value | None = None

    def to_json(self) -> dict[str, Value]:
        return {field: getattr(self, field) for field in FIELDS if getattr(self, field) is not None}


class RateLimits(BaseModel):
    """The values of a provider's rate-limit headers, by what they limit."""

    model_config = models.STRICT

    requests: Quota | None = None
    tokens: Quota | None = None
    input_tokens: Quota | None = None
    output_tokens: Quota | None = None
    images: Quota | None = None

    def value_of(self, resource: str, field: str) -> str | None:
        """The value set for one header, as text; None when the test set none."""
        quota = getattr(self, resource, None) if resource in RESOURCES else None
        value = getattr(quota, field, None) if quota is not None else None
        return None if value is None else str(value)

    def __bool__(self) -> bool:
        return any(self.value_of(resource, field) for resource in RESOURCES for field in FIELDS)

    def to_json(self) -> dict[str, Any]:
        """Only the resources and values that are set."""
        kept: dict[str, Any] = {}
        for resource in RESOURCES:
            quota = getattr(self, resource)
            if quota is not None and quota.to_json():
                kept[resource] = quota.to_json()
        return kept


RateLimitHeader = tuple[str, str, str]
"""One rate-limit header a codec sends: `(header name, resource, field)`."""


def applied(
    headers: Sequence[tuple[str, str]],
    limits: RateLimits,
    names: Sequence[RateLimitHeader],
) -> tuple[tuple[str, str], ...]:
    """`headers` with every rate-limit header carrying the value the test set.

    A header is replaced only when the codec sends it and the test set its value; nothing is
    added, so a limit a protocol has no header for is left out.
    """
    by_name = {name.lower(): (resource, field) for name, resource, field in names}
    sent: list[tuple[str, str]] = []
    for name, value in headers:
        named = by_name.get(name.lower())
        set_to = limits.value_of(*named) if named is not None else None
        sent.append((name, set_to if set_to is not None else value))
    return tuple(sent)


__all__ = [
    "FIELDS",
    "RESOURCES",
    "Quota",
    "RateLimitHeader",
    "RateLimits",
    "applied",
]
