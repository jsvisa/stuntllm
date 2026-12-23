"""The InvokeModel Messages body: the fields Bedrock takes for Claude, and those it refuses."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.anthropic_messages import validate, validate_invoke

HELLO: dict[str, Any] = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "hi"}],
}
HELLO_MESSAGES: dict[str, Any] = {"model": "m", "max_tokens": 16}


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        ({"model": "m"}, "model: Extra inputs are not permitted"),
        ({"stream": True}, "stream: Extra inputs are not permitted"),
        ({"temprature": 1}, "temprature: Extra inputs are not permitted"),
        ({"anthropic_version": "2023-06-01"}, "anthropic_version"),
    ],
)
def test_what_is_refused(extra: dict[str, Any], said: str) -> None:
    assert said in validate_invoke({**HELLO, **extra})[0]


def test_the_body_and_a_betas_fields_are_taken() -> None:
    body = {**HELLO, "anthropic_beta": ["context-1m-2025-08-07"], "context_management": {}}
    assert validate_invoke(body) == []


def test_the_version_is_required() -> None:
    body = {name: value for name, value in HELLO.items() if name != "anthropic_version"}
    assert validate_invoke(body) == ["anthropic_version: Field required"]


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"type": "computer_20241022", "name": "computer", "display_width_px": 8}]},
        {"tools": [{"type": "computer_20250124", "name": "computer", "display_height_px": 8}]},
        {"tools": [{"type": "computer_20251124", "name": "computer", "enable_zoom": True}]},
        {"tools": [{"type": "text_editor_20241022", "name": "str_replace_editor"}]},
        {"tools": [{"type": "bash_20241022", "name": "bash"}]},
        {"tools": [{"type": "mcp_toolset", "mcp_server_name": "s", "default_config": {}}]},
        {"tools": [{"type": None, "name": "f", "input_schema": {}, "cache_control": None}]},
        {"output_format": {"type": "json_schema", "schema": {}}},
        {"cache_control": None},
        {"service_tier": "auto", "container": "c", "mcp_servers": []},
        {"metadata": {"user_id": None}},
        {"output_config": {"effort": None, "format": None, "task_budget": None}},
    ],
)
def test_what_a_claude_body_may_hold(extra: dict[str, Any]) -> None:
    assert validate_invoke({**HELLO, **extra}) == []


@pytest.mark.parametrize(
    "block",
    [
        {"type": "text", "text": "hi", "cache_control": None},
        {"type": "search_result", "source": "s", "title": "t", "content": []},
        {"type": "image", "source": {"type": "file", "file_id": "f"}},
        {"type": "document", "source": {"type": "url", "url": "u"}, "title": None},
        {"type": "server_tool_use", "id": "i", "name": "web_search", "input": {}},
        {"type": "web_search_tool_result", "tool_use_id": "i", "content": []},
        {"type": "compaction", "content": None},
    ],
)
def test_the_blocks_of_the_sdks_types(block: dict[str, Any]) -> None:
    messages = [{"role": "user", "content": [block]}]
    assert validate({**HELLO_MESSAGES, "messages": messages}) == []
    assert validate_invoke({**HELLO, "messages": messages}) == []


def test_a_system_turn_on_invoke_model() -> None:
    turns = [{"role": "user", "content": "hi"}, {"role": "system", "content": "be brief"}]
    assert validate_invoke({**HELLO, "messages": turns}) == []
