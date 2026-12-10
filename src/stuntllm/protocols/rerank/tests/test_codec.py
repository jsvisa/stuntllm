"""rerank.codec: Cohere's rerank shape, read and written, without a server."""

from __future__ import annotations

import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.rerank.codec import RerankCodec, results_of, units_of
from stuntllm.tests.helpers import counter

CODEC = RerankCodec()
DOCUMENTS = [
    "The Eiffel Tower is in Paris.",
    "Berlin is the capital of Germany.",
    "Paris is in France.",
]
BODY = {"model": "rerank-v3.5", "query": "What is the capital of France?", "documents": DOCUMENTS}


def plan_for(
    body: object, directive: dict[str, Any] | None = None, path: str = "/v2/rerank"
) -> ResponsePlan:
    operation = "rerank" if path == "/v2/rerank" else "rerank_v1"
    request = IncomingRequest("POST", path, operation, {}, (), (), json.dumps(body).encode())
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY)
    return build_plan(
        resolved.directive,
        CODEC.parse(request),
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def body_of(
    directive: dict[str, Any] | None = None, body: object = None, path: str = "/v2/rerank"
) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_for(body or BODY, directive, path)).body)


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/v1/rerank", "rerank_v1"),
        Route("POST", "/v2/rerank", "rerank"),
    )
    assert CODEC.name == "rerank"
    assert CODEC.rate_limit_headers == ()


def test_a_request_is_read() -> None:
    request = plan_for({**BODY, "top_n": 2, "return_documents": True}).request
    assert isinstance(request, RequestDescription)
    assert (request.protocol, request.operation, request.model) == (
        "rerank",
        "rerank",
        "rerank-v3.5",
    )
    assert request.documents == tuple(DOCUMENTS)
    assert request.top_n == 2
    assert (
        plan_for({**BODY, "return_documents": True}, path="/v1/rerank").request.return_documents
        is True
    )
    assert request.body_markers == (BODY["query"], DOCUMENTS[-1])
    assert request.stream is False
    assert plan_for(BODY, path="/v1/rerank").request.version == 1


def test_documents_may_be_objects() -> None:
    documents = [{"text": "Paris is in France."}, {"title": "t", "text": "Berlin"}]
    request = plan_for({**BODY, "documents": documents}).request
    assert request.documents == ("Paris is in France.", "Berlin")


def test_a_bad_count_is_read_as_all() -> None:
    for top_n in (0, -1, "3", True):
        assert plan_for({**BODY, "top_n": top_n}).request.top_n == 0


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(IncomingRequest("POST", "/v2/rerank", "rerank", {}, (), (), b"text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the answer ---


def test_the_documents_are_ranked_in_the_order_given() -> None:
    body = body_of({})
    assert list(body) == ["id", "results", "meta"]
    assert body["results"] == [
        {"index": 0, "relevance_score": 0.99},
        {"index": 1, "relevance_score": 0.9801},
        {"index": 2, "relevance_score": 0.970299},
    ]
    assert all(0 < result["relevance_score"] <= 1 for result in body["results"])


def test_top_n_limits_the_results() -> None:
    body = body_of({}, {**BODY, "top_n": 2})
    assert body["results"] == [
        {"index": 0, "relevance_score": 0.99},
        {"index": 1, "relevance_score": 0.9801},
    ]


def test_only_the_v1_api_returns_the_documents_it_ranked() -> None:
    asked = {**BODY, "top_n": 2, "return_documents": True}
    assert body_of({}, asked, path="/v1/rerank")["results"] == [
        {"index": 0, "relevance_score": 0.99, "document": {"text": DOCUMENTS[0]}},
        {"index": 1, "relevance_score": 0.9801, "document": {"text": DOCUMENTS[1]}},
    ]
    assert body_of({}, asked)["results"][0] == {"index": 0, "relevance_score": 0.99}
    assert body_of({}, {**BODY, "top_n": 9})["results"][2]["index"] == 2
    assert body_of({}, {**BODY, "documents": []})["results"] == []


def test_the_meta_of_v2_says_what_the_answer_is_billed_in() -> None:
    meta = body_of({"search_units": 3, "input": 140})["meta"]
    assert meta == {
        "api_version": {"version": "2", "is_deprecated": False, "is_experimental": False},
        "billed_units": {
            "search_units": 3,
            "classifications": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "tokens": {"input_tokens": 140, "output_tokens": 5},
    }


def test_the_meta_of_v1_has_no_tokens() -> None:
    meta = body_of({"search_units": 2}, path="/v1/rerank")["meta"]
    assert meta == {
        "api_version": {"version": "1", "is_experimental": False},
        "billed_units": {
            "search_units": 2,
            "classifications": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }


def test_a_search_unit_is_counted_per_hundred_documents_until_the_test_sets_it() -> None:
    assert units_of(plan_for(BODY)) == 1
    many = {**BODY, "documents": [f"document {index}" for index in range(250)]}
    assert units_of(plan_for(many)) == 3
    assert units_of(plan_for(many, {"search_units": 7})) == 7


def test_the_id_is_the_answers_own() -> None:
    plan = plan_for(BODY, {})
    assert body_of()["id"]
    assert json.loads(CODEC.encode(plan).body)["id"] == plan.id
    assert dict(CODEC.encode(plan).headers)["x-request-id"] == plan.id


def test_there_is_no_stream() -> None:
    plan = plan_for(BODY, {})
    with pytest.raises(NotImplementedError):
        for _ in CODEC.stream(plan):
            pass


def test_results_of_a_plan() -> None:
    assert results_of(plan_for({**BODY, "top_n": 1})) == [{"index": 0, "relevance_score": 0.99}]


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "opening"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "invalid request"),
        (ErrorKind.UNAUTHORIZED, 401, "no api key supplied"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "invalid request: too many tokens"),
        (ErrorKind.RATE_LIMIT, 429, "rate limit exceeded"),
        (ErrorKind.SERVER_ERROR, 500, "internal server error"),
        (ErrorKind.OVERLOADED, 503, "service unavailable"),
    ],
)
def test_an_error_is_a_message(kind: ErrorKind, status: int, opening: str) -> None:
    response: Response = CODEC.error(kind)
    assert response.status == status
    assert json.loads(response.body) == {"message": opening}
    assert dict(response.headers)["content-type"] == "application/json"


def test_an_error_may_carry_the_servers_own_text_status_and_retry_after() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, "query: invalid", status=422)
    assert (response.status, json.loads(response.body)["message"]) == (422, "query: invalid")
    assert dict(CODEC.error(ErrorKind.RATE_LIMIT, retry_after=4).headers)["retry-after"] == "4"
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503
