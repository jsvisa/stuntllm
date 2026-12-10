"""Vertex AI over plain HTTP, against the in-process server: its paths, its stream, `predict`
and the directive's channels on a project's path."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

MODEL = "gemini-2.5-flash"
PUBLISHER = "/projects/stuntllm-tests/locations/us-central1/publishers/google/models"
RESOURCE = f"/v1{PUBLISHER}/{MODEL}"
GENERATE = f"{RESOURCE}:generateContent"
STREAM = f"{RESOURCE}:streamGenerateContent"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> dict[str, Any]:
    return {"contents": [{"role": "user", "parts": [{"text": f"hello {marker(**directive)}"}]}]}


def sse_chunks(http: httpx.Client, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    with http.stream("POST", path, json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("version", ["v1", "v1beta1", "v1beta"])
def test_the_paths_of_every_version(http: httpx.Client, version: str) -> None:
    path = f"/{version}{PUBLISHER}/{MODEL}:generateContent"
    response = http.post(path, json=ask(tag=version))
    assert response.status_code == 200
    assert response.json()["modelVersion"] == MODEL
    entry = http.get("/stuntllm/requests", params={"tag": version}).json()["requests"][0]
    assert (entry["protocol"], entry["path"], entry["model"]) == ("vertex_ai", path, MODEL)


@pytest.mark.parametrize("version", ["v1", "v1beta1", "v1beta"])
def test_the_paths_of_a_locations_own_endpoint(http: httpx.Client, version: str) -> None:
    """On a location's endpoint the path names the publisher and the model only."""
    path = f"/{version}/publishers/google/models/{MODEL}:generateContent"
    assert http.post(path, json=ask(tag=version)).status_code == 200
    entry = http.get("/stuntllm/requests", params={"tag": version}).json()["requests"][0]
    assert (entry["protocol"], entry["model"]) == ("vertex_ai", MODEL)


def test_another_publisher_is_served_the_same_way(http: httpx.Client) -> None:
    path = (
        "/v1/projects/stuntllm-tests/locations/us-central1/publishers/anthropic/models/"
        "claude-test:generateContent"
    )
    assert http.post(path, json=ask(tag="publisher")).status_code == 200
    entry = http.get("/stuntllm/requests", params={"tag": "publisher"}).json()["requests"][0]
    assert entry["model"] == "claude-test"


def test_a_gemini_api_path_is_not_taken_for_vertex_ai(http: httpx.Client) -> None:
    http.post(f"/v1beta/models/{MODEL}:generateContent", json=ask(tag="developer"))
    http.post(GENERATE, json=ask(tag="vertex"))
    entries = http.get("/stuntllm/requests").json()["requests"]
    assert [entry["protocol"] for entry in entries] == ["gemini", "vertex_ai"]


def test_the_label_in_front_of_the_project(http: httpx.Client) -> None:
    assert http.post(f"/gw/dep-a{GENERATE}", json=ask(tag="labelled")).status_code == 200
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert entry["label"] == "gw/dep-a"


def test_a_directive_on_the_path_the_query_or_the_header(http: httpx.Client) -> None:
    plain = {"contents": [{"parts": [{"text": "hello"}]}]}
    by_path = http.post(f"/stuntllm=input=7{GENERATE}", json=plain)
    by_query = http.post(f"{GENERATE}?stuntllm=input%3D9", json=plain)
    by_header = http.post(GENERATE, json=plain, headers={"x-stuntllm": "input=11"})
    for response, count in ((by_path, 7), (by_query, 9), (by_header, 11)):
        assert response.json()["usageMetadata"]["promptTokenCount"] == count
    entries = http.get("/stuntllm/requests").json()["requests"]
    assert [entry["channel"] for entry in entries] == ["url", "url", "header"]


def test_a_marker_in_the_labels(http: httpx.Client) -> None:
    """Vertex AI takes `labels` with a request: a place for a marker of the whole request."""
    body = {"contents": [{"parts": [{"text": "hello"}]}], "labels": {"test": marker(input=5)}}
    assert http.post(GENERATE, json=body).json()["usageMetadata"]["promptTokenCount"] == 5


def test_a_stream_in_both_framings(http: httpx.Client) -> None:
    chunks = sse_chunks(http, f"{STREAM}?alt=sse", ask(text="ok", input=7, output=2))
    assert [list(chunk) for chunk in chunks] == [
        ["candidates"],
        ["candidates", "usageMetadata", "modelVersion"],
    ]
    assert "responseId" not in chunks[-1]
    array = http.post(STREAM, json=ask(text="ok", input=7, output=2)).json()
    assert array == chunks


def test_a_blocked_prompt_and_a_filtered_answer(http: httpx.Client) -> None:
    blocked = http.post(GENERATE, json=ask(fault="content_filter", output=0)).json()
    assert (list(blocked), blocked["promptFeedback"]["blockReason"]) == (
        ["promptFeedback", "usageMetadata"],
        "SAFETY",
    )
    filtered = http.post(GENERATE, json=ask(fault="content_filter")).json()
    assert filtered["candidates"][0]["finishReason"] == "SAFETY"


def test_count_tokens(http: httpx.Client) -> None:
    assert http.post(f"{RESOURCE}:countTokens", json=ask(input=21)).json() == {"totalTokens": 21}


def test_embeddings_through_both_methods(http: httpx.Client) -> None:
    content = {"parts": [{"text": "a text"}]}
    one = http.post(
        f"{RESOURCE}:embedContent",
        json={"content": content, "embedContentConfig": {"outputDimensionality": 3}},
    ).json()
    assert (list(one), len(one["embedding"]["values"])) == (["embedding", "usageMetadata"], 3)
    batch = {
        "requests": [
            {"content": content, "embedContentConfig": {"outputDimensionality": 3}},
            {"content": content, "embedContentConfig": {"outputDimensionality": 3}},
        ]
    }
    many = http.post(f"{RESOURCE}:batchEmbedContents", json=batch).json()
    assert [len(item["values"]) for item in many["embeddings"]] == [3, 3]


def test_predict_over_http(http: httpx.Client) -> None:
    path = f"/v1{PUBLISHER}/text-embedding-005:predict"
    body = {
        "instances": [
            {"content": "first", "task_type": "RETRIEVAL_DOCUMENT"},
            {"content": f"second {marker(characters=99, tag='predict')}"},
        ],
        "parameters": {"outputDimensionality": 4, "autoTruncate": True},
    }
    answer = http.post(path, json=body).json()
    assert list(answer) == ["predictions", "metadata"]
    assert [list(prediction) for prediction in answer["predictions"]] == [
        ["embeddings", "safetyAttributes"],
        ["embeddings", "safetyAttributes"],
    ]
    assert [len(item["embeddings"]["values"]) for item in answer["predictions"]] == [4, 4]
    assert answer["metadata"] == {"billableCharacterCount": 99}
    entry = http.get("/stuntllm/requests", params={"tag": "predict"}).json()["requests"][0]
    assert (entry["model"], entry["usage"]["characters"], entry["usage"]["input_tokens"]) == (
        "text-embedding-005",
        99,
        10,
    )


def test_errors_in_the_shared_error_format(http: httpx.Client) -> None:
    for fault, status, name in (
        ("429", 429, "RESOURCE_EXHAUSTED"),
        ("500", 500, "INTERNAL"),
        ("context_too_long", 400, "INVALID_ARGUMENT"),
    ):
        response = http.post(GENERATE, json=ask(fault=fault))
        error = response.json()["error"]
        assert (response.status_code, error["code"], error["status"]) == (status, status, name)
    unknown = http.post(f"{RESOURCE}:generateAnswer", json=ask())
    assert unknown.status_code == 400
    assert "generateAnswer" in unknown.json()["error"]["message"]


def test_the_faults_of_the_connection(http: httpx.Client) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        sse_chunks(http, f"{STREAM}?alt=sse", ask(text="abcdefghijkl", fault="cut"))
    with pytest.raises(httpx.TransportError):
        http.post(GENERATE, json=ask(fault="reset"))
    with pytest.raises(httpx.RemoteProtocolError):
        http.post(GENERATE, json=ask(fault="hang", delay_ms=200))
