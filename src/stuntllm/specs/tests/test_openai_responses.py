"""The Responses request spec: what it refuses in the API's words, and what it leaves alone."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.openai_responses import validate

CALL = {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"}
OUTPUT = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"messages": []}, "Unknown parameter: 'messages'."),
        ({"max_tokens": 5}, "Unknown parameter: 'max_tokens'."),
        ({"reasoning": {"type": "x"}}, "Unknown parameter: 'reasoning.type'."),
        (
            {"input": [{"role": "user", "content": "hi", "name": "n"}]},
            "Unknown parameter: 'input[0].name'.",
        ),
        ({"input": [{"role": "user"}]}, "Missing required parameter: 'input[0].content'."),
        (
            {"input": [{"type": "message", "content": "hi"}]},
            "Missing required parameter: 'input[0].role'.",
        ),
        (
            {"tools": [{"type": "function", "function": {"name": "f"}}]},
            "Missing required parameter: 'tools[0].name'.",
        ),
        (
            {"text": {"format": {"type": "json_schema", "schema": {}}}},
            "Missing required parameter: 'text.format.name'.",
        ),
        ({"input": [{"role": "wizard", "content": "hi"}]}, "input[0].role: 'wizard' is not one of"),
        ({"temperature": 3}, "temperature: 3 is above the maximum of 2"),
        ({"max_output_tokens": 1}, "max_output_tokens: 1 is below the minimum of 16"),
        ({"input": 7}, "input: expected str, got int"),
    ],
)
def test_what_is_refused(body: dict[str, Any], said: str) -> None:
    assert said in validate({"model": "m", **body})[0]


@pytest.mark.parametrize(
    "body",
    [
        {"model": "m", "input": "hi"},
        {"model": "m", "input": "hi", "client_metadata": {"session_id": "s"}},
        {"prompt": {"id": "pmpt_1"}},
        {"model": "m", "input": [{"role": "user", "content": [{"type": "input_text"}]}]},
        {"model": "m", "input": [CALL, OUTPUT, {"type": "reasoning", "summary": []}]},
        {"model": "m", "input": [{"id": "msg_1"}, {"type": "a_type_of_next_year", "x": 1}]},
        {"model": "m", "tools": [{"type": "web_search", "anything": True}]},
        {"model": "m", "temperature": None, "tools": None, "text": {"format": {"type": "text"}}},
        {"model": "m", "reasoning": {"effort": "low", "summary": "auto"}, "tool_choice": "auto"},
    ],
)
def test_what_is_taken(body: dict[str, Any]) -> None:
    assert validate(body) == []
