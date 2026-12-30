"""Zod's format patterns: each string in the table is one its pattern takes, and only that
pattern, to the character, is filled."""

from __future__ import annotations

import re

import pytest

from stuntllm.core.instances import NoInstance, instance_of
from stuntllm.core.zod_patterns import ZOD_PATTERNS

FORMAT_OF = {
    "user@example.com": "email",
    "00000000-0000-4000-8000-000000000000": "uuid",
    "2000-01-01": "date",
    "2000-01-01T00:00:00Z": "date-time",
    "P1D": "duration",
    "192.0.2.1": "ipv4",
    "2001:db8::1": "ipv6",
}


def test_the_table_is_of_fourteen_patterns() -> None:
    assert len(ZOD_PATTERNS) == 14


@pytest.mark.parametrize(("pattern", "value"), ZOD_PATTERNS.items(), ids=list(range(14)))
def test_a_zod_pattern_is_filled_with_a_string_it_takes(pattern: str, value: str) -> None:
    assert re.fullmatch(pattern, value, re.ASCII)
    schema = {"type": "string", "pattern": pattern}
    assert instance_of(schema) == value
    # As Zod writes it, with the format beside the pattern where it has one.
    if value in FORMAT_OF:
        assert instance_of({**schema, "format": FORMAT_OF[value]}) == value


@pytest.mark.parametrize("pattern", list(ZOD_PATTERNS)[:2])
def test_a_pattern_that_differs_is_not_filled(pattern: str) -> None:
    with pytest.raises(NoInstance):
        instance_of({"type": "string", "pattern": pattern + " "})


def test_a_string_that_is_not_the_tables_is_not_vouched_for() -> None:
    email = next(iter(ZOD_PATTERNS))
    with pytest.raises(NoInstance):
        instance_of({"type": "string", "pattern": email, "const": "a@example.com"})
    with pytest.raises(NoInstance):
        instance_of({"type": "string", "pattern": email, "minLength": 100})
