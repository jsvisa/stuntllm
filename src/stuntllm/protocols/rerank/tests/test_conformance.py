"""Cohere's official SDK for the v2 API, and plain HTTP for the v1 one it no longer serves."""

from __future__ import annotations

import json
from typing import Any

import cohere
import httpx
import pytest
from cohere import ClientV2

from stuntllm.conftest import TEST_KEY, close_cohere

DOCUMENTS = [
    "The Eiffel Tower is in Paris.",
    "Berlin is the capital of Germany.",
    "Paris is the capital of France.",
]
QUERY = "What is the capital of France?"
MODEL = "rerank-v3.5"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ranked(**directive: Any) -> dict[str, list, dict[str, str]]:
    return {
        "model": MODEL,
        "query": f"{QUERY} {marker(**directive)}",
        "documents": DOCUMENTS,
    }


def v1(http: httpx.Client, body: dict[str, Any]) -> httpx.Response:
    return http.post("/v1/rerank", json=body)


def test_a_rerank_through_the_sdk(cohere_client: ClientV2) -> None:
    result = cohere_client.rerank(
        model=MODEL, query=f"{QUERY} {marker(tag='sdk')}", documents=DOCUMENTS, top_n=2
    )
    assert result.id
    assert [(item.index, item.relevance_score) for item in result.results] == [
        (0, 0.99),
        (1, 0.9801),
    ]
    assert result.meta is not None
    assert result.meta.billed_units is not None
    assert result.meta.billed_units.search_units == 1


def test_the_v1_api_returns_the_documents_it_ranked(http: httpx.Client) -> None:
    body = {**ranked(), "top_n": 1, "return_documents": True}
    (item,) = v1(http, body).json()["results"]
    assert item == {
        "index": 0,
        "relevance_score": 0.99,
        "document": {"text": DOCUMENTS[0]},
    }


def test_what_the_answer_is_billed_in(cohere_client: ClientV2) -> None:
    many = [f"document {index}" for index in range(250)]
    result = cohere_client.rerank(model=MODEL, query=f"{QUERY} {marker()}", documents=many)
    assert result.meta is not None
    assert result.meta.billed_units is not None
    assert result.meta.billed_units.search_units == 3, "one search unit per hundred documents"
    set_units = cohere_client.rerank(
        model=MODEL, query=f"{QUERY} {marker(search_units=7, input=140, output=3)}", documents=many
    )
    assert set_units.meta is not None
    assert set_units.meta.billed_units is not None
    assert set_units.meta.billed_units.search_units == 7
    assert set_units.meta.tokens is not None
    assert (set_units.meta.tokens.input_tokens, set_units.meta.tokens.output_tokens) == (140, 3)


def test_a_score_is_between_zero_and_one_and_falls(cohere_client: ClientV2) -> None:
    result = cohere_client.rerank(model=MODEL, query=f"{QUERY} {marker()}", documents=DOCUMENTS)
    scores = [item.relevance_score for item in result.results]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < score <= 1 for score in scores)


def test_the_v1_route_over_plain_http(http: httpx.Client) -> None:
    """Cohere's SDK no longer serves its v1 API, so that shape is checked with plain HTTP."""
    response = v1(http, ranked(search_units=2))
    assert response.status_code == 200
    body = response.json()
    assert body["meta"] == {
        "api_version": {"version": "1", "is_experimental": False},
        "billed_units": {
            "search_units": 2,
            "classifications": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }
    assert len(body["results"]) == len(DOCUMENTS)


def test_a_marker_in_the_last_document(http: httpx.Client) -> None:
    body = {
        "model": MODEL,
        "query": QUERY,
        "documents": [*DOCUMENTS[:2], f"{DOCUMENTS[2]} {marker(search_units=4)}"],
    }
    assert v1(http, body).json()["meta"]["billed_units"]["search_units"] == 4


def test_the_log_keeps_what_the_answer_is_billed_in(
    cohere_client: ClientV2, http: httpx.Client
) -> None:
    cohere_client.rerank(
        model=MODEL, query=f"{QUERY} {marker(search_units=5, tag='units')}", documents=DOCUMENTS
    )
    entry = http.get("/stuntllm/requests", params={"tag": "units"}).json()["requests"][0]
    assert (entry["protocol"], entry["model"], entry["stream"]) == ("rerank", MODEL, False)
    assert entry["usage"]["search_units"] == 5
    assert entry["body"]["query"].endswith("]]")


def test_the_key_is_never_logged(cohere_client: ClientV2, http: httpx.Client) -> None:
    cohere_client.rerank(model=MODEL, query=QUERY, documents=DOCUMENTS)
    assert TEST_KEY not in http.get("/stuntllm/requests").text


def test_a_rate_limit(cohere_client: ClientV2) -> None:
    with pytest.raises(cohere.errors.TooManyRequestsError) as caught:
        cohere_client.rerank(
            model=MODEL, query=f"{QUERY} {marker(fault='429')}", documents=DOCUMENTS
        )
    assert caught.value.status_code == 429


def test_an_unauthorized_request(cohere_client: ClientV2) -> None:
    with pytest.raises(cohere.errors.UnauthorizedError) as caught:
        cohere_client.rerank(
            model=MODEL, query=f"{QUERY} {marker(fault='unauthorized')}", documents=DOCUMENTS
        )
    assert caught.value.status_code == 401


def test_an_invalid_request(cohere_client: ClientV2) -> None:
    with pytest.raises(cohere.errors.BadRequestError) as caught:
        cohere_client.rerank(
            model=MODEL, query=f"{QUERY} {marker(fault='400')}", documents=DOCUMENTS
        )
    assert caught.value.status_code == 400


def test_a_bad_directive_says_what_is_wrong(cohere_client: ClientV2) -> None:
    with pytest.raises(cohere.errors.BadRequestError) as caught:
        cohere_client.rerank(
            model=MODEL, query=f"{QUERY} {marker(search_units=-1)}", documents=DOCUMENTS
        )
    assert "search_units" in caught.value.body["message"]
    assert "body channel" in caught.value.body["message"]


def test_reset_is_a_connection_error(cohere_client: ClientV2) -> None:
    """The client does not wrap a dropped connection: it is the HTTP library's own error."""
    with pytest.raises(httpx.RemoteProtocolError):
        cohere_client.rerank(
            model=MODEL, query=f"{QUERY} {marker(fault='reset')}", documents=DOCUMENTS
        )


def test_the_label_in_front_of_the_route(server_url: str, http: httpx.Client) -> None:
    client = ClientV2(base_url=f"{server_url}/gw/dep-a", api_key=TEST_KEY, timeout=15)
    try:
        client.rerank(model=MODEL, query=f"{QUERY} {marker(tag='labelled')}", documents=DOCUMENTS)
    finally:
        # A client of its own, so it is let go here as the shared fixture lets go of its own.
        close_cohere(client)
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["path"]) == ("gw/dep-a", "/gw/dep-a/v2/rerank")
