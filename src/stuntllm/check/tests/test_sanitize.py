"""What of a real answer is written down: its structure, and nothing that names anyone."""

from __future__ import annotations

import json

import pytest

from stuntllm.check import sanitize

# Invented values in the forms vendors use; none is a credential.
NAMES = [
    "sk-proj-AbCd1234EfGh5678",
    "Bearer abc.def.ghi",
    "org-9f8e7d6c5b4a",
    "proj_A1b2C3d4",
    "user-12345abc",
    "chatcmpl-9xYz12345",
    "msg_01AbCdEfGhIj",
    "req_011CQabc123",
    "someone@example.com",
    "https://api.example.com/v1/orgs/acme",
    "123e4567-e89b-12d3-a456-426614174000",
    "192.168.10.20",
    "A1b2C3d4E5f6G7h8I9j0K1l2",
]


@pytest.mark.parametrize("secret", NAMES)
def test_what_looks_like_a_credential_an_id_or_an_address_is_taken_out(secret: str) -> None:
    text = sanitize.redact(f"Rate limit reached for {secret} on requests.")
    assert secret not in text
    assert text.startswith("Rate limit reached for ")


def test_a_body_keeps_its_structure_and_none_of_its_values() -> None:
    body = {
        "id": "chatcmpl-9xYz12345",
        "object": "chat.completion",
        "created": 1766500000,
        "model": "ft:gpt-4o:acme-corp::abc",
        "system_fingerprint": "fp_44709d6fcb",
        "organization": "Acme Corp",
        "account_name": "Acme Corp",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Acme Corp says hello",
                    "tool_calls": [{"id": "call_abc12345", "type": "function"}],
                },
            }
        ],
        "usage": {"prompt_tokens": 9},
    }
    kept = sanitize.body(body)
    assert "acme" not in json.dumps(kept).lower()
    assert kept["id"] == "chatcmpl-placeholder"
    assert kept["created"] == 0
    assert kept["object"] == "chat.completion"
    assert kept["choices"][0]["finish_reason"] == "tool_calls"
    assert kept["choices"][0]["message"]["role"] == "assistant"
    assert kept["choices"][0]["message"]["tool_calls"][0]["id"] == "call_placeholder"
    assert kept["usage"] == {"prompt_tokens": 9}


def test_an_error_message_is_dropped_unless_it_is_asked_for() -> None:
    body = {
        "error": {
            "message": "Acme Corp (org-9f8e7d6c5b4a) is over its limit",
            "type": "requests",
            "code": "rate_limit_exceeded",
        }
    }
    assert sanitize.body(body)["error"] == {
        "message": "placeholder",
        "type": "requests",
        "code": "rate_limit_exceeded",
    }
    kept = sanitize.body(body, messages=True, names=["acme corp"])["error"]["message"]
    assert kept == "redacted (redacted) is over its limit"
    anthropic = {"type": "error", "error": {"type": "api_error", "message": "for Acme"}}
    assert sanitize.body(anthropic)["error"]["message"] == "placeholder"


def test_a_fine_tuned_model_loses_its_owner() -> None:
    assert sanitize.model_name("ft:gpt-4o:acme-corp::abc") == "ft:gpt-4o:redacted"
    assert sanitize.model_name("gpt-4o-mini") == "gpt-4o-mini"


def test_a_stream_keeps_one_of_the_events_that_come_in_a_row() -> None:
    delta = {"choices": [{"delta": {"content": "secret words"}}]}
    events = [(None, delta), (None, delta), (None, delta), (None, "[DONE]")]
    assert sanitize.stream(events) == [
        {
            "event": None,
            "data": {"choices": [{"delta": {"content": "placeholder"}}]},
            "repeats": True,
        },
        {"event": None, "data": "[DONE]"},
    ]


def test_only_the_names_of_a_vendors_headers_are_listed() -> None:
    names = ["X-Request-Id", "openai-organization", "set-cookie", "x-ratelimit-limit-tokens"]
    assert sanitize.headers(names) == ["x-ratelimit-limit-tokens", "x-request-id"]
