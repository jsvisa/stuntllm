"""Rate-limit response headers: what a provider says about its limits, set by a test.

A provider reports its limits in response headers under its own names (`x-ratelimit-remaining-
requests` at OpenAI, `anthropic-ratelimit-requests-remaining` at Anthropic). A directive says
what they carry by what they limit, so the same directive means the same on every protocol,
and each codec lists the names of its own headers: `core` then puts the values in place.

A codec sends its rate-limit headers whether or not a test sets them: their values are fixed
placeholders until then. A subscription's usage is reported the same way, under
`usage_headers`: Anthropic's `anthropic-ratelimit-unified-*` and the `x-codex-*` Codex reads.
Those are sent only when a test sets a window's value.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Any, Final

from pydantic import AfterValidator, BaseModel, Field, StrictInt, StrictStr

from stuntllm.core import models


def _header(value: str | int) -> str | int:
    if isinstance(value, str) and not all(
        char == "\t" or " " <= char <= "~" or "\xa0" <= char <= "\xff" for char in value
    ):
        raise ValueError(
            "a response header cannot carry it: a control character, a lone surrogate or a "
            "character past Latin-1"
        )
    return value


# On the union, not on its `str` side: the key an error names is then the key, and no more.
Value = Annotated[StrictStr | StrictInt, AfterValidator(_header)]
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

WINDOWS: Final[tuple[str, ...]] = ("five_hour", "seven_day")
"""The windows a subscription's usage is counted in."""

WINDOW_FIELDS: Final[tuple[str, ...]] = ("utilization", "reset")

WINDOW_MINUTES: Final[dict[str, str]] = {"five_hour": "300", "seven_day": "10080"}
"""How long each window is, as Codex reports it."""


class Quota(BaseModel):
    """The three values a limit is reported in: what is allowed, what is left, when it resets."""

    model_config = models.STRICT

    limit: Value | None = None
    remaining: Value | None = None
    reset: Value | None = None

    def to_json(self) -> dict[str, Value]:
        return {field: getattr(self, field) for field in FIELDS if getattr(self, field) is not None}


class Window(BaseModel):
    """What a subscription's window says: how much of it is used, and when it resets."""

    model_config = models.STRICT

    utilization: Annotated[float, Field(strict=True, ge=0, le=1)] | None = None
    """The share of the window that is used: `0.5` is half of it, `1` is all of it."""
    reset: Annotated[int, Field(strict=True, ge=0)] | None = None
    """When the window resets: seconds since the epoch, a whole number, not negative."""

    def to_json(self) -> dict[str, float | int]:
        return {
            field: getattr(self, field)
            for field in WINDOW_FIELDS
            if getattr(self, field) is not None
        }


class RateLimits(BaseModel):
    """The values of a provider's rate-limit headers, by what they limit."""

    model_config = models.STRICT

    requests: Quota | None = None
    tokens: Quota | None = None
    input_tokens: Quota | None = None
    output_tokens: Quota | None = None
    images: Quota | None = None
    five_hour: Window | None = None
    seven_day: Window | None = None

    def value_of(self, resource: str, field: str) -> str | None:
        """The value set for one header, as text; None when the test set none.

        A window has two values of its own, `utilization` and `reset`, and two it answers from
        them: `used_percent` is the utilization as a share of 100, and `window_minutes` the
        window's length, sent once anything of the window is set.
        """
        if resource in WINDOWS:
            return self._window_value(resource, field)
        quota = getattr(self, resource, None) if resource in RESOURCES else None
        value = getattr(quota, field, None) if quota is not None else None
        return None if value is None else str(value)

    def _window_value(self, window: str, field: str) -> str | None:
        used: Window | None = getattr(self, window)
        if used is None:
            return None
        if field == "utilization":
            return None if used.utilization is None else str(used.utilization)
        if field == "reset":
            return None if used.reset is None else str(used.reset)
        if field == "used_percent":
            if used.utilization is None:
                return None
            # A plain decimal, in base ten: `0.29` is `29`, never `28.999999999999996`.
            return format((Decimal(str(used.utilization)) * 100).normalize(), "f")
        if field == "window_minutes":
            if used.utilization is None and used.reset is None:
                return None
            return WINDOW_MINUTES[window]
        return None

    def __bool__(self) -> bool:
        own = any(self.value_of(resource, field) for resource in RESOURCES for field in FIELDS)
        return own or any(
            self.value_of(window, field) for window in WINDOWS for field in WINDOW_FIELDS
        )

    def to_json(self) -> dict[str, Any]:
        """Only the resources, values and windows that are set."""
        kept: dict[str, Any] = {}
        for resource in RESOURCES:
            quota = getattr(self, resource)
            if quota is not None and quota.to_json():
                kept[resource] = quota.to_json()
        for window in WINDOWS:
            used = getattr(self, window)
            if used is not None and used.to_json():
                kept[window] = used.to_json()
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


def usage_values(
    limits: RateLimits, names: Sequence[RateLimitHeader]
) -> tuple[tuple[str, str], ...]:
    """The usage headers the test set a value for, in the order the codec lists them.

    Nothing is added for a value the test left out, so a protocol sends no usage header until a
    test asks for one.
    """
    return tuple(
        (name, value)
        for name, resource, field in names
        if (value := limits.value_of(resource, field)) is not None
    )


__all__ = [
    "FIELDS",
    "RESOURCES",
    "WINDOWS",
    "Quota",
    "RateLimitHeader",
    "RateLimits",
    "Window",
    "applied",
    "usage_values",
]
