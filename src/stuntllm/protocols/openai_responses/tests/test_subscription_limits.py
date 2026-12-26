"""A subscription's limit over OpenAI Responses: the wire, through the server.

The `x-codex-*` headers and the 429 body are what ChatGPT's backend tells Codex; every line here
is one of section 5's promises for them.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from stuntllm.core.faults import ErrorKind
from stuntllm.protocols.openai_responses.codec import LIMIT_MESSAGES

RESPONSES = "/v1/responses"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    return {"model": "gpt-test", "input": f"hello {marker(**directive)}", **request}


def post(client: httpx.Client, directive: dict[str, Any], **request: Any) -> httpx.Response:
    return client.post(RESPONSES, json=body_of(directive, **request))


def test_a_used_up_plan_is_a_429_that_names_the_plan(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit"})
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["type"] == "usage_limit_reached"
    assert error["plan_type"] == "pro"
    assert error["limit_window_minutes"] == 300
    assert error["message"] == LIMIT_MESSAGES[ErrorKind.USAGE_LIMIT]
    resets_at = error["resets_at"]
    assert isinstance(resets_at, int), "Codex reads it as seconds since the epoch"
    assert abs(resets_at - (time.time() + 3600)) < 120
    assert response.headers["x-codex-primary-used-percent"] == "100"
    assert response.headers["x-codex-primary-window-minutes"] == "300"
    assert abs(int(response.headers["x-codex-primary-reset-at"]) - resets_at) == 0
    assert not [name for name in response.headers if name.startswith("x-codex-secondary-")]
    assert "retry-after" not in response.headers
    # The plain headers keep their placeholders: the window is not one of them.
    assert response.headers["x-ratelimit-remaining-requests"] == "4999"


def test_a_team_plan_on_the_week_is_said_that_way(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit", "plan": "team", "window": "seven_day"})
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["plan_type"] == "team"
    assert error["limit_window_minutes"] == 10080
    assert response.headers["x-codex-secondary-used-percent"] == "100"
    assert response.headers["x-codex-secondary-window-minutes"] == "10080"
    assert "x-codex-secondary-reset-at" in response.headers
    assert not [name for name in response.headers if name.startswith("x-codex-primary-")]


def test_a_plan_that_does_not_have_codex_is_told_so(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_not_included"})
    assert response.status_code == 429
    error = response.json()["error"]
    assert error == {
        "type": "usage_not_included",
        "plan_type": "free",
        "message": LIMIT_MESSAGES[ErrorKind.USAGE_NOT_INCLUDED],
    }
    assert "retry-after" not in response.headers
    assert not [name for name in response.headers if name.startswith("x-codex-")]


def test_any_plan_the_directive_names_is_carried(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit", "plan": "prolite"})
    assert response.status_code == 429
    assert response.json()["error"]["plan_type"] == "prolite"


def test_a_plain_rate_limit_also_carries_a_set_window(http: httpx.Client) -> None:
    response = post(
        http,
        {
            "fault": "rate_limit",
            "retry_after": 2,
            "rate_limits": {"five_hour": {"utilization": 0.5}},
        },
    )
    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.headers["x-codex-primary-used-percent"] == "50"
    assert response.headers["x-codex-primary-window-minutes"] == "300"


def test_an_answer_carries_a_set_window(http: httpx.Client) -> None:
    response = post(http, {"rate_limits": {"five_hour": {"utilization": 0.4}}})
    assert response.status_code == 200
    assert response.headers["x-codex-primary-used-percent"] == "40"
    assert response.headers["x-codex-primary-window-minutes"] == "300"


def test_a_stream_gets_the_same_rejection(http: httpx.Client) -> None:
    response = post(http, {"fault": "usage_limit"}, stream=True)
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["type"] == "usage_limit_reached"
    assert error["plan_type"] == "pro"
