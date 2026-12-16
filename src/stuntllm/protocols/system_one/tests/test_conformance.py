"""A decision model over the wire: what a client that routes on its answer sees."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
import pytest

PATH = "/api/alpha/decisions"
MODEL = "typesafe/jev-1.13"
CRITERIA = {"advantage": "The capable candidate wins.", "no_advantage": "Anything else."}


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> dict[str, Any]:
    """A judge's request, as Switchyard sends it, with the directive in the task."""
    return {
        "model": MODEL,
        "state": {"task": [{"role": "user", "content": f"Fix it. {marker(**directive)}"}]},
        "questions": {
            "route": {"type": "choice", "instructions": "Which wins?", "criteria": CRITERIA}
        },
    }


def advantage(response: httpx.Response) -> float:
    """What the router compares with its cutoff: the probability of `advantage`."""
    return response.json()["answers"]["route"]["probabilities"]["advantage"]


@pytest.mark.parametrize(("forced", "cutoff_met"), [(0.9, True), (0.05, False)])
def test_a_test_forces_a_candidate_across_the_cutoff(
    http: httpx.Client, forced: float, cutoff_met: bool
) -> None:
    cutoff = 0.4
    response = http.post(PATH, json=ask(decision={"probabilities": {"advantage": forced}}))
    assert response.status_code == 200
    assert (advantage(response) > cutoff) is cutoff_met
    assert response.json()["answers"]["route"]["choice"] == (
        "advantage" if cutoff_met else "no_advantage"
    )


def test_the_other_route_and_the_default_directive(http: httpx.Client) -> None:
    on_systemone = http.post("/v1/systemone", json=ask())
    assert on_systemone.status_code == 200
    assert advantage(on_systemone) == 0.5


def test_the_decision_travels_on_any_channel(http: httpx.Client) -> None:
    plain = {**ask(), "state": {"task": "Fix it."}}  # no marker: the other channels speak
    in_header = http.post(
        PATH, json=plain, headers={"x-stuntllm": 'decision={"probabilities": {"advantage": 0.7}}'}
    )
    assert advantage(in_header) == pytest.approx(0.7)
    in_path = http.post('/gw/stuntllm=decision={"choice":"no_advantage"}' + PATH, json=plain)
    assert in_path.json()["answers"]["route"]["choice"] == "no_advantage"


def test_a_decision_that_names_no_option_is_a_400_that_says_so(http: httpx.Client) -> None:
    response = http.post(PATH, json=ask(decision={"probabilities": {"adv": 0.9}}))
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == 400
    assert "no option 'adv'" in error["message"]


def test_a_bad_directive_says_what_is_wrong(http: httpx.Client) -> None:
    response = http.post(PATH, json=ask(decision={"probabilities": {"advantage": 2}}))
    assert response.status_code == 400
    assert "decision.probabilities" in response.json()["error"]["message"]


def test_a_malformed_request_is_a_400(http: httpx.Client) -> None:
    assert http.post(PATH, json={**ask(), "model": ""}).status_code == 400
    assert http.post(PATH, content=b"nope").status_code == 400


@pytest.mark.parametrize(
    ("fault", "status", "message"),
    [
        ("unauthorized", 401, "No auth credentials found"),
        ("400", 400, "Invalid request"),
        ("429", 429, "Rate limit exceeded"),
        ("500", 500, "Internal Server Error"),
        ("502", 502, "Internal Server Error"),
        ("overloaded", 503, "No available model provider"),
    ],
)
def test_the_errors_a_client_handles(
    http: httpx.Client, fault: str, status: int, message: str
) -> None:
    response = http.post(PATH, json=ask(fault=fault))
    assert response.status_code == status
    assert response.json() == {"error": {"code": status, "message": message}}


def test_a_rate_limit_says_when_to_retry(http: httpx.Client) -> None:
    response = http.post(PATH, json=ask(fault="429", retry_after=7))
    assert response.headers["retry-after"] == "7"


def test_a_slow_answer_is_late_and_then_complete(http: httpx.Client) -> None:
    started = time.monotonic()
    response = http.post(PATH, json=ask(fault="slow", delay_ms=300))
    assert time.monotonic() - started >= 0.3
    assert response.status_code == 200
    assert "answers" in response.json()


def test_a_hang_outlasts_the_clients_timeout(http: httpx.Client) -> None:
    with pytest.raises(httpx.ReadTimeout):
        http.post(PATH, json=ask(fault="hang", delay_ms=5000), timeout=0.5)


def test_a_reset_is_a_connection_error(http: httpx.Client) -> None:
    with pytest.raises(httpx.TransportError):
        http.post(PATH, json=ask(fault="reset"))


def test_the_log_keeps_the_decision_and_the_usage(http: httpx.Client) -> None:
    http.post(PATH, json=ask(decision={"choice": "advantage"}, tag="judge", input=77))
    entry = http.get("/stuntllm/requests", params={"tag": "judge"}).json()["requests"][0]
    assert (entry["protocol"], entry["model"], entry["stream"]) == ("system_one", MODEL, False)
    assert entry["usage"]["input_tokens"] == 77
    assert entry["directive"]["decision"] == {"choice": "advantage"}
