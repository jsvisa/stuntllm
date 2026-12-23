"""The helper that compares a mock's answer with a sample's shape."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from stuntllm.tests import samples


def test_every_key_of_the_sample_is_checked_in_order() -> None:
    mock: dict[str, Any] = {"a": 1, "b": "x", "c": [1, 2], "extra": None}
    samples.assert_shape(mock, {"c": [0, 0], "b": "placeholder", "a": 0})
    with pytest.raises(AssertionError, match=r"\$\.b is missing"):
        samples.assert_shape({"a": 1}, {"b": "x"})
    with pytest.raises(AssertionError, match=r"3 items were expected, got 1"):
        samples.assert_shape({"a": [1]}, {"a": [0, 0, 0]})


def test_a_list_of_any_length_is_only_checked_to_be_a_list() -> None:
    for length in (0, 3, 1536):
        samples.assert_shape({"embedding": [0.5] * length}, {"embedding": samples.ANY_LENGTH})
    with pytest.raises(AssertionError, match=r"an object was expected, got list"):
        samples.assert_shape({"embedding": [0.5]}, {"embedding": {"values": samples.ANY_LENGTH}})
    with pytest.raises(AssertionError, match=r"a list was expected"):
        samples.assert_shape({"embedding": "abc"}, {"embedding": samples.ANY_LENGTH})


def test_a_string_under_a_named_key_is_not_a_placeholder() -> None:
    with pytest.raises(AssertionError, match=r"'STOP' was expected, got 'SAFETY'"):
        samples.assert_shape({"finishReason": "SAFETY"}, {"finishReason": "STOP"})
    samples.assert_shape({"finishReason": "STOP"}, {"finishReason": "STOP"})
    # Anywhere else a string stands for whatever text the provider sends.
    samples.assert_shape({"text": "anything"}, {"text": "placeholder"})


def test_no_file_of_the_package_is_a_recording() -> None:
    """A recorded sample is kept outside this repository, so nothing under `src/` is pinned."""
    source = Path(__file__).parents[2]
    marked = re.compile(rb'"pinned"\s*:\s*true')
    found = [
        str(path.relative_to(source))
        for path in source.rglob("*")
        if path.is_file()
        and path.suffix not in {".py", ".pyc"}
        and marked.search(path.read_bytes())
    ]
    assert found == []
