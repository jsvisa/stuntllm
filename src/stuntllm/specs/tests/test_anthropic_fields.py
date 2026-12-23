"""The Messages fields the SDK's types name, which the diff found the spec without."""

from __future__ import annotations

from typing import Any

from stuntllm.specs.anthropic_messages import validate, validate_count

HELLO: dict[str, Any] = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def test_a_tool_of_anthropics_own_brings_no_schema() -> None:
    search = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}

    assert validate({**HELLO, "max_tokens": 8, "tools": [search]}) == []
    assert validate({**HELLO, "max_tokens": 8, "tools": [{"name": "f"}]}) == [
        "tools.0.input_schema: Field required"
    ]


def test_the_newer_fields_are_taken() -> None:
    block = {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    body = {**HELLO, "messages": [{"role": "user", "content": [block]}], "inference_geo": "us"}

    assert validate({**body, "max_tokens": 8}) == []
    assert validate_count(HELLO | {"cache_control": {"type": "ephemeral"}}) == []
