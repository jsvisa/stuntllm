"""The request log of a mock that stands in for vendors: what each entry keeps, and the file.

An entry names the provider that answered it and keeps the answer it sent, so a session can be
read after the fact. A `log_file` has every entry as one JSON line, and no credential reaches
either, in the file as in memory.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anthropic
import httpx
import pytest

from stuntllm.testing import Running, running
from stuntllm.vendors.tests.test_usage import PROVIDERS, USAGE, ask, claude_at

LIMITED = {"anthropic": PROVIDERS["anthropic"]}
"""One declared provider, enough to stand in."""

SECRET_HEADERS = {
    "x-api-key": "sk-live-api-key",
    "Authorization": "Bearer sk-live-authorization",
    "x-amz-security-token": "live-session-token",
}
"""Credentials as real clients send them; none may reach an entry."""

CALL = (
    '[[stuntllm:{"text": "", "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}]}]]'
)
"""A marker scripting a tool call and nothing else."""


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The file's entries, one per line, and nothing else on a line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    assert all(line.startswith("{") and line.endswith("}") for line in lines)
    return [json.loads(line) for line in lines]


@pytest.fixture
def mock() -> Iterator[Running]:
    with running(providers=LIMITED, usage=USAGE) as running_mock:
        yield running_mock


def test_an_entry_keeps_the_answer_it_sent(mock: Running) -> None:
    claude = claude_at(mock.url)
    try:
        claude.messages.create(model="claude-plain", max_tokens=64, messages=ask(f"hi {CALL}"))
        claude.messages.create(
            model="claude-legacy",
            max_tokens=4096,
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=ask(),
        )
    finally:
        claude.close()
    call, thought = mock.requests(label="anthropic")[:2]
    assert call["answer"] == {
        "text": "",
        "thinking": "",
        "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}],
        "stop": "tool_calls",
    }
    answer = thought["answer"]
    assert answer["tool_calls"] == []
    assert answer["stop"] == "end_turn"
    # The thinking block as long as the reasoning, and the text as long as the rest.
    assert 75 * 4 - 1 <= len(answer["thinking"]) <= 75 * 4 + 30
    assert 75 * 4 - 1 <= len(answer["text"]) <= 75 * 4 + 30


def test_an_error_keeps_no_answer(mock: Running) -> None:
    with httpx.Client(base_url=mock.url, timeout=15) as client:
        unknown = client.post(
            "/anthropic/v1/messages",
            json={"model": "claude-nope", "max_tokens": 16, "messages": ask()},
        )
        unprefixed = client.post(
            "/v1/messages", json={"model": "claude-plain", "max_tokens": 16, "messages": ask()}
        )
        refused = client.post(
            "/anthropic/v1/messages", json={"model": "claude-plain", "max_tokens": 16}
        )
    assert (unknown.status_code, unprefixed.status_code, refused.status_code) == (404, 404, 400)
    entries = mock.requests()
    assert [entry["status"] for entry in entries] == [404, 404, 400]
    assert [entry["answer"] for entry in entries] == [None, None, None]
    assert [entry["provider"] for entry in entries] == ["anthropic", None, "anthropic"]


def test_the_log_file_keeps_every_entry_as_one_line_and_no_credential(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    with running(providers=LIMITED, usage=USAGE, log_file=str(path)) as mock:
        claude = anthropic.Anthropic(
            base_url=f"{mock.url}/anthropic",
            api_key="sk-live-api-key",
            default_headers=SECRET_HEADERS,
            max_retries=0,
            timeout=15.0,
        )
        try:
            claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
            claude.messages.create(model="claude-plain", max_tokens=64, messages=ask("again"))
        finally:
            claude.close()
        with httpx.Client(base_url=mock.url, timeout=15) as client:
            client.post(
                "/anthropic/v1/messages",
                json={"model": "claude-nope", "max_tokens": 16, "messages": ask()},
                headers=SECRET_HEADERS,
            )
        in_memory = mock.requests()
    written = read_lines(path)
    # The file is the log, entry for entry: the same entries, each on a line of its own.
    assert written == in_memory
    assert [entry["provider"] for entry in written] == ["anthropic"] * 3
    assert [entry["answer"] is None for entry in written] == [False, False, True]
    text = path.read_text(encoding="utf-8")
    for secret in SECRET_HEADERS.values():
        assert secret not in text
    assert "sk-live" not in text
    assert "live-session" not in text


def test_the_file_keeps_what_the_in_memory_log_has_forgotten(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    with running(providers=LIMITED, usage=USAGE, log_file=str(path), log_capacity=2) as mock:
        claude = claude_at(mock.url)
        try:
            for _ in range(3):
                claude.messages.create(model="claude-plain", max_tokens=64, messages=ask())
        finally:
            claude.close()
        kept = [entry["id"] for entry in mock.requests()]
    assert kept == [2, 3]
    assert [entry["id"] for entry in read_lines(path)] == [1, 2, 3]


def test_the_body_limit_cuts_a_long_body_and_says_so() -> None:
    with running(providers=LIMITED, usage=USAGE, body_limit=400) as mock:
        claude = claude_at(mock.url)
        try:
            claude.messages.create(
                model="claude-plain", max_tokens=4096, messages=ask("word " * 200)
            )
        finally:
            claude.close()
        (entry,) = mock.requests()
    assert entry["truncated"] is True
    body = entry["body"]
    assert isinstance(body, str)
    assert len(body) == 400
    assert entry["body_bytes"] > 400
    # The answer is kept whole whatever became of the request.
    assert entry["answer"]["text"].endswith(".")
