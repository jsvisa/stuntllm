"""The Gemini API over plain HTTP, against the in-process server: its routes, its two ways of
streaming, the directive's channels, the request log and the faults."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx
import pytest

from stuntllm.transports import samples

MODEL = "gemini-2.5-flash"
RESOURCE = f"/v1beta/models/{MODEL}"
GENERATE = f"{RESOURCE}:generateContent"
STREAM = f"{RESOURCE}:streamGenerateContent"
PLACEHOLDER_KEY = "stuntllm-placeholder-key"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> dict[str, Any]:
    return {"contents": [{"role": "user", "parts": [{"text": f"hello {marker(**directive)}"}]}]}


def sse_chunks(http: httpx.Client, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    """The answers of a server-sent event stream, read as they arrive."""
    with http.stream("POST", path, json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


# --- routes ---


@pytest.mark.parametrize(
    "path",
    [
        GENERATE,
        f"/v1/models/{MODEL}:generateContent",
        "/v1beta/tunedModels/my-tuner:generateContent",
        "/v1/tunedModels/my-tuner:generateContent",
    ],
)
def test_every_route_answers(http: httpx.Client, path: str) -> None:
    response = http.post(path, json=ask())
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json; charset=UTF-8"
    assert response.json()["candidates"][0]["content"]["parts"] == [{"text": "ok"}]


def test_the_model_is_the_log_s_even_for_a_tuned_model(http: httpx.Client) -> None:
    http.post("/v1beta/tunedModels/my-tuner:generateContent", json=ask(tag="tuned"))
    (entry,) = http.get("/stuntllm/requests").json()["requests"]
    assert (entry["protocol"], entry["model"], entry["stream"], entry["status"]) == (
        "gemini",
        "my-tuner",
        False,
        200,
    )


def test_a_get_is_not_a_method_of_the_route(http: httpx.Client) -> None:
    response = http.get(GENERATE)
    assert (response.status_code, response.headers["allow"]) == (405, "POST")


def test_an_unknown_method_is_refused_in_the_error_format(http: httpx.Client) -> None:
    response = http.post(f"{RESOURCE}:summarizeContent", json=ask())
    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["status"]) == (400, "INVALID_ARGUMENT")
    assert "summarizeContent" in error["message"]


# --- a stream ---


def test_a_stream_as_server_sent_events(http: httpx.Client) -> None:
    chunks = sse_chunks(http, f"{STREAM}?alt=sse", ask(text="Hello there", input=7, output=2))
    assert [chunk["candidates"][0]["content"]["parts"] for chunk in chunks[:-1]] == [
        [{"text": "Hell"}],
        [{"text": "o th"}],
        [{"text": "ere"}],
    ]
    last = chunks[-1]
    assert last["candidates"][0] == {
        "content": {"parts": [], "role": "model"},
        "finishReason": "STOP",
        "index": 0,
    }
    assert last["usageMetadata"] == {
        "promptTokenCount": 7,
        "candidatesTokenCount": 2,
        "totalTokenCount": 9,
    }
    assert last["modelVersion"] == MODEL


def test_a_stream_as_one_json_array(http: httpx.Client) -> None:
    """Without `alt=sse` the same stream is one JSON array, written as it is made."""
    response = http.post(STREAM, json=ask(text="Hello there", input=7, output=2))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json; charset=UTF-8"
    array = response.json()
    assert isinstance(array, list)
    assert len(array) == 4
    assert array[-1]["candidates"][0]["finishReason"] == "STOP"
    assert array[-1]["usageMetadata"]["totalTokenCount"] == 9
    # Only `alt=sse` asks for events; any other value, or none, gets the array.
    other = http.post(f"{STREAM}?alt=json", json=ask(text="ok")).json()
    assert other[0]["candidates"][0]["content"]["parts"] == [{"text": "ok"}]


def test_the_log_says_a_request_streamed(http: httpx.Client) -> None:
    http.post(f"{STREAM}?alt=sse", json=ask(tag="events"))
    http.post(STREAM, json=ask(tag="array"))
    entries = http.get("/stuntllm/requests").json()["requests"]
    assert [(entry["tag"], entry["stream"]) for entry in entries] == [
        ("events", True),
        ("array", True),
    ]


def test_a_picture_in_a_stream(http: httpx.Client) -> None:
    directive = {"blocks": [{"type": "text", "text": "here"}, {"type": "image"}], "tag": "pic"}
    chunks = sse_chunks(http, f"{STREAM}?alt=sse", ask(**directive))
    parts = [chunk["candidates"][0]["content"]["parts"][0] for chunk in chunks[:-1]]
    assert parts[0] == {"text": "here"}
    assert base64.b64decode(parts[1]["inlineData"]["data"]) == samples.image().data


# --- the content filter in both of its shapes ---


def test_a_filtered_answer_and_a_blocked_prompt(http: httpx.Client) -> None:
    filtered = http.post(GENERATE, json=ask(fault="content_filter")).json()
    assert filtered["candidates"][0]["finishReason"] == "SAFETY"
    assert "promptFeedback" not in filtered
    blocked = http.post(GENERATE, json=ask(fault="content_filter", output=0)).json()
    assert "candidates" not in blocked
    assert blocked["promptFeedback"]["blockReason"] == "SAFETY"


def test_the_filter_shapes_in_a_stream(http: httpx.Client) -> None:
    filtered = sse_chunks(http, f"{STREAM}?alt=sse", ask(fault="content_filter"))
    assert [chunk["candidates"][0]["finishReason"] for chunk in filtered] == ["SAFETY"]
    blocked = sse_chunks(http, f"{STREAM}?alt=sse", ask(fault="content_filter", output=0))
    assert [list(chunk) for chunk in blocked] == [["promptFeedback", "usageMetadata"]]


# --- where a directive travels ---


def test_the_label_in_front_of_the_route(http: httpx.Client) -> None:
    path = f"/gw/dep-a{GENERATE}"
    assert http.post(path, json=ask(tag="labelled")).status_code == 200
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"]) == ("gw/dep-a", "gemini")


def test_a_directive_on_the_path_the_query_or_the_header(http: httpx.Client) -> None:
    plain = {"contents": [{"parts": [{"text": "hello"}]}]}
    by_path = http.post(f"/stuntllm=input=7{GENERATE}", json=plain)
    by_query = http.post(f"{GENERATE}?stuntllm=input%3D9", json=plain)
    by_header = http.post(GENERATE, json=plain, headers={"x-stuntllm": "input=11"})
    for response, count in ((by_path, 7), (by_query, 9), (by_header, 11)):
        assert response.json()["usageMetadata"]["promptTokenCount"] == count
    entries = http.get("/stuntllm/requests").json()["requests"]
    assert [entry["channel"] for entry in entries] == ["url", "url", "header"]
    assert entries[0]["label"] == "", "a segment that carries a directive is not part of the label"


def test_a_directive_on_the_query_beside_alt_sse(http: httpx.Client) -> None:
    plain = {"contents": [{"parts": [{"text": "hello"}]}]}
    chunks = sse_chunks(http, f"{STREAM}?alt=sse&stuntllm=output%3D2", plain)
    assert chunks[-1]["usageMetadata"]["candidatesTokenCount"] == 2
    assert len(chunks) == 2


def test_the_body_wins_over_the_url(http: httpx.Client) -> None:
    response = http.post(f"{GENERATE}?stuntllm=input%3D9", json=ask(input=3))
    assert response.json()["usageMetadata"]["promptTokenCount"] == 3


def test_a_bad_directive_says_what_is_wrong(http: httpx.Client) -> None:
    response = http.post(GENERATE, json=ask(input=-1))
    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["status"]) == (400, "INVALID_ARGUMENT")
    assert "input" in error["message"]
    assert "body channel" in error["message"]
    hello = {"contents": [{"parts": [{"text": "hello"}]}]}
    on_url = http.post(f"{GENERATE}?stuntllm=no_such_key%3D1", json=hello)
    assert "no_such_key" in on_url.json()["error"]["message"]
    assert "url channel" in on_url.json()["error"]["message"]


# --- the request log ---


def test_an_api_key_is_never_recorded_however_it_travels(http: httpx.Client) -> None:
    plain = {"contents": [{"parts": [{"text": "hello"}]}]}
    in_query = http.post(f"{GENERATE}?key={PLACEHOLDER_KEY}", json=plain)
    in_header = http.post(GENERATE, json=plain, headers={"x-goog-api-key": PLACEHOLDER_KEY})
    assert (in_query.status_code, in_header.status_code) == (200, 200)
    log = http.get("/stuntllm/requests").text
    assert PLACEHOLDER_KEY not in log
    (first, second) = http.get("/stuntllm/requests").json()["requests"]
    assert first["path"] == GENERATE, "the query, which may carry a key, is not part of the path"
    assert second["headers"]["x-goog-api-key"] == "<redacted>"


def test_a_picture_in_the_prompt_is_logged_by_what_it_is(http: httpx.Client) -> None:
    picture = samples.image()
    body = ask(tag="with a picture")
    body["contents"][0]["parts"].insert(
        0,
        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(picture.data).decode()}},
    )
    assert http.post(GENERATE, json=body).status_code == 200
    log = http.get("/stuntllm/requests")
    assert base64.b64encode(picture.data).decode() not in log.text
    entry = log.json()["requests"][0]
    assert entry["body"]["contents"][0]["parts"][0] == {
        "inlineData": {
            "mimeType": "image/png",
            "data": {"content_type": "image/png", "size": picture.size},
        }
    }
    assert entry["body"]["contents"][0]["parts"][1]["text"].endswith("]]")


def test_a_file_by_uri_is_logged_as_it_is(http: httpx.Client) -> None:
    body = ask(tag="by uri")
    body["contents"][0]["parts"].insert(
        0, {"fileData": {"mimeType": "image/png", "fileUri": "https://example.invalid/a.png"}}
    )
    http.post(GENERATE, json=body)
    (entry,) = http.get("/stuntllm/requests", params={"tag": "by uri"}).json()["requests"]
    assert entry["body"]["contents"][0]["parts"][0]["fileData"]["fileUri"].endswith("a.png")


def test_the_log_keeps_the_usage_that_was_answered(http: httpx.Client) -> None:
    http.post(GENERATE, json=ask(tag="usage", input=3, output=4, reasoning=1, image_tokens=2))
    entry = http.get("/stuntllm/requests", params={"tag": "usage"}).json()["requests"][0]
    assert entry["usage"] == {
        "input_tokens": 3,
        "output_tokens": 4,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 1,
        "image_tokens": 2,
    }


# --- what a test sets that has no place here ---


def test_google_reports_no_limits_in_headers_so_none_are_set(http: httpx.Client) -> None:
    limits = {"rate_limits": {"requests": {"remaining": "3"}, "tokens": {"limit": 100}}}
    response = http.post(GENERATE, json=ask(**limits))
    assert response.status_code == 200
    assert not [name for name in response.headers if "ratelimit" in name.lower()]


def test_a_cache_write_has_no_field_to_go_in(http: httpx.Client) -> None:
    usage = http.post(GENERATE, json=ask(cache_write=500)).json()["usageMetadata"]
    assert usage == {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}


# --- cache: auto ---


LONG = "x" * 8000


def cache_body(turn: str) -> dict[str, Any]:
    return {
        "systemInstruction": {"parts": [{"text": LONG}]},
        "contents": [{"role": "user", "parts": [{"text": f"{turn} {marker(cache='auto')}"}]}],
    }


def test_the_implicit_cache_counts_what_an_earlier_request_shared(http: httpx.Client) -> None:
    first = http.post(GENERATE, json=cache_body("first")).json()["usageMetadata"]
    assert first["promptTokenCount"] > 2000, "the system instruction alone is 2000 tokens"
    assert "cachedContentTokenCount" not in first
    second = http.post(GENERATE, json=cache_body("second")).json()["usageMetadata"]
    cached = second["cachedContentTokenCount"]
    assert cached % 128 == 0
    assert 1024 <= cached <= second["promptTokenCount"]
    other_label = http.post(f"/dep-1{GENERATE}", json=cache_body("second")).json()["usageMetadata"]
    assert "cachedContentTokenCount" not in other_label, "another label has its own cache"
    counted = http.post(f"{RESOURCE}:countTokens", json=cache_body("first")).json()
    assert counted["totalTokens"] == first["promptTokenCount"]


def test_count_tokens(http: httpx.Client) -> None:
    counted = http.post(f"{RESOURCE}:countTokens", json=ask(input=21, cache_read=4))
    assert counted.json() == {"totalTokens": 21, "cachedContentTokenCount": 4}


# --- embeddings ---


def test_embeddings_over_http(http: httpx.Client) -> None:
    content = {"parts": [{"text": f"a text {marker(input=21, tag='embed')}"}]}
    one = http.post(
        f"{RESOURCE}:embedContent", json={"content": content, "outputDimensionality": 3}
    ).json()
    assert list(one) == ["embedding", "usageMetadata"]
    assert len(one["embedding"]["values"]) == 3
    assert one["usageMetadata"] == {"promptTokenCount": 21, "totalTokenCount": 21}
    batch = {
        "requests": [
            {
                "model": f"models/{MODEL}",
                "content": {"parts": [{"text": "one"}]},
                "outputDimensionality": 2,
            },
            {
                "model": f"models/{MODEL}",
                "content": {"parts": [{"text": "two"}]},
                "outputDimensionality": 2,
            },
        ]
    }
    many = http.post(f"{RESOURCE}:batchEmbedContents", json=batch).json()
    assert [len(item["values"]) for item in many["embeddings"]] == [2, 2]
    assert many["embeddings"][0]["values"] != many["embeddings"][1]["values"]
    entry = http.get("/stuntllm/requests", params={"tag": "embed"}).json()["requests"][0]
    assert (entry["model"], entry["usage"]["input_tokens"]) == (MODEL, 21)


# --- errors ---


@pytest.mark.parametrize(
    ("fault", "status", "name"),
    [
        ("429", 429, "RESOURCE_EXHAUSTED"),
        ("500", 500, "INTERNAL"),
        ("overloaded", 503, "UNAVAILABLE"),
        ("unauthorized", 401, "UNAUTHENTICATED"),
        ("context_too_long", 400, "INVALID_ARGUMENT"),
    ],
)
def test_every_error_kind(http: httpx.Client, fault: str, status: int, name: str) -> None:
    response = http.post(GENERATE, json=ask(fault=fault))
    assert response.status_code == status
    error = response.json()["error"]
    assert list(error)[:3] == ["code", "message", "status"]
    assert (error["code"], error["status"]) == (status, name)
    assert response.headers["content-type"] == "application/json; charset=UTF-8"
    assert ("retry-after" in response.headers) == (fault == "429")


def test_a_rate_limit_says_how_long_to_wait(http: httpx.Client) -> None:
    response = http.post(GENERATE, json=ask(fault="429", retry_after=7))
    assert response.headers["retry-after"] == "7"
    assert response.json()["error"]["details"][-1]["retryDelay"] == "7s"
    entry = http.get("/stuntllm/requests").json()["requests"][0]
    assert (entry["status"], entry["usage"]) == (429, None), "an error carries no usage"


def test_an_error_on_a_stream_route_is_a_complete_error(http: httpx.Client) -> None:
    response = http.post(f"{STREAM}?alt=sse", json=ask(fault="429", retry_after=0))
    assert (response.status_code, response.headers["content-type"].split(";")[0]) == (
        429,
        "application/json",
    )
    assert response.json()["error"]["status"] == "RESOURCE_EXHAUSTED"


# --- faults of the connection and the stream ---


def test_slow_waits_before_the_first_byte(http: httpx.Client) -> None:
    started = time.monotonic()
    response = http.post(GENERATE, json=ask(fault="slow", delay_ms=250))
    assert response.status_code == 200
    assert time.monotonic() - started >= 0.2


def test_a_cut_stream_ends_before_its_last_answer(http: httpx.Client) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        sse_chunks(http, f"{STREAM}?alt=sse", ask(text="abcdefghijkl", fault="cut"))
    # An array that is cut is a body that ends early: the client cannot even read it as JSON.
    with pytest.raises(httpx.RemoteProtocolError):
        http.post(STREAM, json=ask(text="abcdefghijkl", fault="cut"))


def test_a_cut_body_stops_mid_way(http: httpx.Client) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        http.post(GENERATE, json=ask(fault="cut"))


def test_a_midstream_error_is_sent_in_the_framing_of_the_stream(http: httpx.Client) -> None:
    with http.stream(
        "POST", f"{STREAM}?alt=sse", json=ask(text="abcdefghijkl", fault="midstream")
    ) as response:
        text = "".join(response.iter_text())
    frames = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
    assert frames[0]["candidates"][0]["content"]["parts"] == [{"text": "abcd"}]
    assert list(frames[-1]) == ["error"]
    assert (frames[-1]["error"]["code"], frames[-1]["error"]["status"]) == (503, "UNAVAILABLE")

    array = http.post(STREAM, json=ask(text="abcdefghijkl", fault="midstream")).json()
    assert len(array) == 3
    assert list(array[-1]) == ["error"]
    assert [item["candidates"][0]["content"]["parts"][0]["text"] for item in array[:-1]] == [
        "abcd",
        "efgh",
    ]


def test_hang_and_reset_drop_the_connection(http: httpx.Client) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        http.post(GENERATE, json=ask(fault="hang", delay_ms=200))
    with pytest.raises(httpx.TransportError):
        http.post(GENERATE, json=ask(fault="reset"))


def test_a_retry_succeeds_once_the_fault_is_spent(http: httpx.Client) -> None:
    directive = {"fault": "429", "fail_times": 1, "tag": "retry"}
    assert http.post(GENERATE, json=ask(**directive)).status_code == 429
    assert http.post(GENERATE, json=ask(**directive)).status_code == 200
