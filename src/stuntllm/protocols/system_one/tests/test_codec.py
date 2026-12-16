"""system_one.codec: a decision request read and a decision answered, without a server."""

from __future__ import annotations

import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.system_one.codec import SystemOneCodec, answers_of
from stuntllm.tests.helpers import counter

CODEC = SystemOneCodec()
ROUTE = {
    "type": "choice",
    "instructions": "Pick.",
    "criteria": {"advantage": "A wins", "no_advantage": None},
}
BODY: dict[str, Any] = {
    "model": "typesafe/jev-1.13",
    "state": {"task": "Write a haiku."},
    "questions": {"route": ROUTE},
}
MIXED: dict[str, Any] = {
    **BODY,
    "questions": {
        "route": ROUTE,
        "easy": {"type": "noul", "instructions": "Easy?", "criteria": {"true": "yes"}},
        "hard": {"type": "score", "instructions": "How hard?", "criteria": ["Easy", "Mid", "Hard"]},
    },
}


def incoming(body: object, path: str = "/api/alpha/decisions") -> IncomingRequest:
    operation = "decisions" if path == "/api/alpha/decisions" else "systemone"
    return IncomingRequest("POST", path, operation, {}, (), (), json.dumps(body).encode())


def plan_for(
    body: object = BODY, directive: dict[str, Any] | None = None, path: str = "/api/alpha/decisions"
) -> ResponsePlan:
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY)
    return build_plan(
        resolved.directive,
        CODEC.parse(incoming(body, path)),
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def answers(directive: dict[str, Any] | None = None, body: object = BODY) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_for(body, directive)).body)["answers"]


def refused(directive: dict[str, Any], body: object = BODY) -> str:
    plan = plan_for(body, directive)
    with pytest.raises(RefusedError) as caught:
        CODEC.settle(plan.request, plan.directive)
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    return caught.value.message


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/api/alpha/decisions", "decisions"),
        Route("POST", "/v1/systemone", "systemone"),
    )
    assert CODEC.name == "system_one"


def test_a_request_is_read() -> None:
    request = plan_for(MIXED).request
    assert (request.protocol, request.operation, request.model) == (
        "system_one",
        "decisions",
        "typesafe/jev-1.13",
    )
    assert [(q.id, q.kind, q.options) for q in request.questions] == [
        ("route", "choice", ("advantage", "no_advantage")),
        ("easy", "noul", ()),
        ("hard", "score", ("0", "1", "2")),
    ]
    assert request.stream is False
    assert plan_for(BODY, path="/v1/systemone").request.operation == "systemone"


def test_the_marker_may_sit_in_the_state_or_in_a_question() -> None:
    request = plan_for(BODY).request
    assert request.body_markers == (BODY["state"], BODY["questions"])
    assert plan_for({**BODY, "state": ""}).request.body_markers == (BODY["questions"],)


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ({**BODY, "model": ""}, "model: a model id is required"),
        ({k: v for k, v in BODY.items() if k != "model"}, "model: a model id is required"),
        ({**BODY, "questions": {}}, "questions: at least one question is required"),
        ({**BODY, "questions": ["route"]}, "questions: at least one question is required"),
        ({**BODY, "questions": {"q": 3}}, "questions.q: must be an object"),
        (
            {**BODY, "questions": {"q": {"type": "rank"}}},
            "questions.q.type: must be one of noul, choice, score",
        ),
        (
            {**BODY, "questions": {"q": {"type": "choice", "criteria": {}}}},
            "questions.q.criteria: needs at least one option",
        ),
        (
            {**BODY, "questions": {"q": {"type": "score", "criteria": ["only"]}}},
            "questions.q.criteria: needs at least two levels",
        ),
    ],
)
def test_a_request_the_service_would_refuse_is_refused(body: object, problem: str) -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming(body))
    assert (caught.value.kind, caught.value.message) == (ErrorKind.INVALID_REQUEST, problem)


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError):
        CODEC.parse(IncomingRequest("POST", "/api/alpha/decisions", "decisions", {}, (), (), b"x"))


# --- the answer ---


def test_the_answer_has_the_clients_fields() -> None:
    body = json.loads(CODEC.encode(plan_for(BODY, {"input": 40, "output": 2})).body)
    assert list(body) == ["id", "model", "answers", "usage"]
    assert body["model"] == "typesafe/jev-1.13"
    assert body["usage"] == {"input_tokens": 40, "output_tokens": 2, "total_tokens": 42}


def test_without_a_decision_a_choice_is_uniform_and_selects_the_first_option() -> None:
    assert answers()["route"] == {
        "type": "choice",
        "choice": "advantage",
        "probabilities": {"advantage": 0.5, "no_advantage": 0.5},
        "confidence": 0.5,
    }
    every = answers(body=MIXED)
    assert every["easy"] == {"type": "noul", "noul": 0.5}
    assert every["hard"] == {"type": "score", "score": 1.0}


def test_a_probability_forces_a_candidate_and_the_rest_is_shared() -> None:
    forced = answers({"decision": {"probabilities": {"advantage": 0.8}}})["route"]
    assert forced["choice"] == "advantage"
    assert forced["probabilities"] == pytest.approx({"advantage": 0.8, "no_advantage": 0.2})
    other = answers({"decision": {"probabilities": {"advantage": 0.1}}})["route"]
    assert other["choice"] == "no_advantage"
    assert other["probabilities"] == pytest.approx({"advantage": 0.1, "no_advantage": 0.9})
    assert other["confidence"] == pytest.approx(0.9)


def test_a_full_distribution_is_sent_as_given() -> None:
    probabilities = {"advantage": 0.25, "no_advantage": 0.75}
    route = answers({"decision": {"probabilities": probabilities}})["route"]
    assert route["probabilities"] == probabilities


def test_a_choice_alone_takes_most_of_the_probability() -> None:
    route = answers({"decision": {"choice": "no_advantage"}})["route"]
    assert route["choice"] == "no_advantage"
    assert route["probabilities"] == pytest.approx({"advantage": 0.1, "no_advantage": 0.9})


def test_the_choice_may_differ_from_the_likeliest_option() -> None:
    route = answers({"decision": {"choice": "no_advantage", "probabilities": {"advantage": 0.9}}})[
        "route"
    ]
    assert route["choice"] == "no_advantage"
    assert route["probabilities"]["advantage"] == 0.9


def test_confidence_is_the_tests_when_it_sets_one() -> None:
    assert answers({"decision": {"confidence": 0.3}})["route"]["confidence"] == 0.3
    assert answers({"decision": {"confidence": 0.3}}, MIXED)["easy"]["confidence"] == 0.3


def test_a_question_has_its_own_answer_over_the_shared_one() -> None:
    decision = {
        "probabilities": {"advantage": 0.9},
        "noul": 0.1,
        "questions": {"route": {"probabilities": {"advantage": 0.2}}, "hard": {"score": 2}},
    }
    every = answers({"decision": decision}, MIXED)
    assert every["route"]["probabilities"] == pytest.approx({"advantage": 0.2, "no_advantage": 0.8})
    assert every["easy"]["noul"] == 0.1
    assert every["hard"] == {"type": "score", "score": 2.0}


def test_a_score_may_carry_a_distribution_over_its_levels() -> None:
    decision = {"questions": {"hard": {"score": 1.5, "probabilities": {"2": 0.6, "0": 0.1}}}}
    hard = answers({"decision": decision}, MIXED)["hard"]
    assert hard["probabilities"] == pytest.approx({"0": 0.1, "1": 0.3, "2": 0.6})


def test_the_log_keeps_the_decision_as_written() -> None:
    directive = parse_directive({"decision": {"probabilities": {"advantage": 0.8}}})
    assert directive.to_json()["decision"] == {"probabilities": {"advantage": 0.8}}
    assert parse_directive({}).to_json()["decision"] is None


# --- what a directive may not say ---


@pytest.mark.parametrize(
    ("decision", "problem"),
    [
        ({"probabilities": {"adv": 0.5}}, "question 'route' has no option 'adv'"),
        ({"choice": "adv"}, "question 'route' has no option 'adv'"),
        ({"probabilities": {"advantage": 0.6, "no_advantage": 0.6}}, "must sum to 1"),
        ({"probabilities": {"advantage": 0.6, "no_advantage": 0.3}}, "must sum to 1"),
        ({"questions": {"nope": {"noul": 0.5}}}, "the request has no question 'nope'"),
        ({"questions": {"route": {"noul": 0.5}}}, "is a choice and takes no 'noul'"),
    ],
)
def test_a_decision_that_does_not_fit_the_request_is_refused(
    decision: dict[str, Any], problem: str
) -> None:
    assert problem in refused({"decision": decision})


def test_a_score_beyond_its_rubric_is_refused() -> None:
    message = refused({"decision": {"questions": {"hard": {"score": 2.5}}}}, MIXED)
    assert "is at most 2" in message


def test_a_choice_with_no_choice_question_is_refused() -> None:
    only = {**BODY, "questions": {"easy": MIXED["questions"]["easy"]}}
    assert "answer a choice question" in refused({"decision": {"choice": "advantage"}}, only)


def test_a_probability_is_between_zero_and_one() -> None:
    with pytest.raises(ValueError, match="probabilities"):
        parse_directive({"decision": {"probabilities": {"advantage": 1.5}}})
    with pytest.raises(ValueError, match="decision"):
        parse_directive({"decision": {"unknown": 1}})


def test_answers_of_a_request() -> None:
    request = plan_for(MIXED).request
    assert list(answers_of(request, None)) == ["route", "easy", "hard"]  # type: ignore[arg-type]


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "message"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "Invalid request"),
        (ErrorKind.UNAUTHORIZED, 401, "No auth credentials found"),
        (ErrorKind.RATE_LIMIT, 429, "Rate limit exceeded"),
        (ErrorKind.SERVER_ERROR, 500, "Internal Server Error"),
        (ErrorKind.OVERLOADED, 503, "No available model provider"),
    ],
)
def test_an_error_is_openrouters(kind: ErrorKind, status: int, message: str) -> None:
    response = CODEC.error(kind)
    assert response.status == status
    assert json.loads(response.body) == {"error": {"code": status, "message": message}}


def test_an_error_may_carry_the_tests_status_text_and_retry_after() -> None:
    response = CODEC.error(ErrorKind.SERVER_ERROR, "upstream down", status=502)
    assert (response.status, json.loads(response.body)["error"]) == (
        502,
        {"code": 502, "message": "upstream down"},
    )
    assert dict(CODEC.error(ErrorKind.RATE_LIMIT, retry_after=4).headers)["retry-after"] == "4"


def test_there_is_no_stream() -> None:
    with pytest.raises(NotImplementedError):
        CODEC.stream(plan_for())
