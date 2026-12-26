"""A subscription's limit over Anthropic Messages: the wire, through the server.

The `anthropic-ratelimit-unified-*` headers are what Claude's backend tells Claude Code; every
line here is one of section 5's promises for them.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from stuntllm.core.faults import ErrorKind
from stuntllm.protocols.anthropic_compat import message

MESSAGES = "/v1/messages"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    return {
        "model": "claude-test",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": f"hello {marker(**directive)}"}],
        **request,
    }


def post(client: httpx.Client, directive: dict[str, Any], **request: Any) -> httpx.Response:
    return client.post(MESSAGES, json=body_of(directive, **request))


def limit_of(name: str) -> str:
    return f"anthropic-ratelimit-unified-{name}"


def test_a_used_up_plan_is_rejected_with_its_windows(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit"})
    assert response.status_code == 429
    assert response.headers[limit_of("status")] == "rejected"
    assert response.headers[limit_of("representative-claim")] == "five_hour"
    assert response.headers[limit_of("5h-status")] == "rejected"
    assert response.headers[limit_of("7d-status")] == "allowed"
    assert response.headers[limit_of("5h-utilization")] == "1.0"
    reset = int(response.headers[limit_of("5h-reset")])
    assert abs(reset - (time.time() + 3600)) < 120, "the filled window resets in an hour"
    # The other window is untouched: no values of it, and no `retry-after` either.
    assert limit_of("7d-utilization") not in response.headers
    assert limit_of("7d-reset") not in response.headers
    assert "retry-after" not in response.headers
    # The plain headers keep their placeholders: the window is not one of them.
    assert response.headers["anthropic-ratelimit-requests-remaining"] == "999"
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": message.ERROR_MESSAGES[ErrorKind.USAGE_LIMIT],
        },
    }


def test_a_seven_day_claim_names_that_window(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit", "window": "seven_day"})
    assert response.status_code == 429
    assert response.headers[limit_of("representative-claim")] == "seven_day"
    assert response.headers[limit_of("7d-status")] == "rejected"
    assert response.headers[limit_of("5h-status")] == "allowed"
    assert response.headers[limit_of("7d-utilization")] == "1.0"
    assert limit_of("7d-reset") in response.headers
    assert limit_of("5h-utilization") not in response.headers
    assert limit_of("5h-reset") not in response.headers


def test_a_stream_gets_the_same_rejection(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit"}, stream=True)
    assert response.status_code == 429
    assert response.headers[limit_of("status")] == "rejected"
    assert response.headers[limit_of("representative-claim")] == "five_hour"
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": message.ERROR_MESSAGES[ErrorKind.USAGE_LIMIT],
        },
    }


def test_a_plan_that_has_no_such_limit_is_a_plain_rate_limit(http: httpx.Client) -> None:
    """Anthropic has no way to say `usage_not_included`: its plain 429 is the answer."""
    response = post(http, {"fault": "usage_not_included"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "1"
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert not [name for name in response.headers if "unified" in name]


def test_a_plain_rate_limit_also_carries_a_set_window(http: httpx.Client) -> None:
    response = post(
        http,
        {
            "fault": "rate_limit",
            "retry_after": 3,
            "rate_limits": {"five_hour": {"utilization": 0.9}},
        },
    )
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert response.headers[limit_of("5h-utilization")] == "0.9"
    assert not [
        name
        for name in response.headers
        if name.startswith(limit_of("")) and name.endswith("status")
    ]


def test_an_answer_carries_a_set_window_without_a_status(http: httpx.Client) -> None:
    response = post(http, {"rate_limits": {"five_hour": {"utilization": 0.4}}})
    assert response.status_code == 200
    assert response.headers[limit_of("5h-utilization")] == "0.4"
    assert not [
        name
        for name in response.headers
        if name.startswith(limit_of("")) and name.endswith("status")
    ]


def test_the_limit_clears_after_fail_times(http: httpx.Client) -> None:
    first = post(http, {"fault": "usage_limit", "fail_times": 1})
    assert first.status_code == 429
    second = post(http, {"fault": "usage_limit", "fail_times": 1})
    assert second.status_code == 200
