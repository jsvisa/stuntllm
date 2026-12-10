"""An OpenAI-compatible provider over plain HTTP: DeepSeek has no client library of its own.

OpenAI's SDK speaks to it too, since the shape is OpenAI's; that is checked once at the end.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import OpenAI

PATH = "/deepseek/chat/completions"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> dict[str, list, dict[str, str]]:
    return {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": f"hello {marker(**directive)}"}],
    }


def chunks_of(http: httpx.Client, body: dict[str, Any], path: str = PATH) -> list[dict[str, Any]]:
    with http.stream("POST", path, json=body) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


def test_a_completion_and_its_usage(http: httpx.Client) -> None:
    response = http.post(PATH, json=ask(input=1000, output=200, cache_read=300))
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "ok"
    assert body["model"] == "deepseek-chat"
    usage = body["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (
        1000,
        200,
        1200,
    )
    assert (usage["prompt_cache_hit_tokens"], usage["prompt_cache_miss_tokens"]) == (300, 700)


def test_both_paths_of_the_provider(http: httpx.Client) -> None:
    assert http.post(PATH, json=ask(tag="short")).status_code == 200
    assert http.post("/deepseek/v1/chat/completions", json=ask(tag="versioned")).status_code == 200
    entries = http.get("/stuntllm/requests").json()["requests"]
    assert [(entry["protocol"], entry["label"], entry["path"]) for entry in entries] == [
        ("openai_compatible", "", "/deepseek/chat/completions"),
        ("openai_compatible", "", "/deepseek/v1/chat/completions"),
    ]


def test_the_label_in_front_of_the_provider(http: httpx.Client) -> None:
    http.post(f"/gw/dep-a{PATH}", json=ask(tag="labelled"))
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert entry["label"] == "gw/dep-a"


def test_a_reasoner_answers_its_reasoning_in_a_field_of_the_message(http: httpx.Client) -> None:
    body = ask(thinking="first the weather", text="calling")
    body["model"] = "deepseek-reasoner"
    message = http.post(PATH, json=body).json()["choices"][0]["message"]
    assert (message["reasoning_content"], message["content"]) == ("first the weather", "calling")
    asked = {**ask(thinking="first the weather", text="calling"), "thinking": {"type": "enabled"}}
    assert http.post(PATH, json=asked).json()["choices"][0]["message"]["reasoning_content"] == (
        "first the weather"
    )


def test_a_stream_puts_the_reasoning_first(http: httpx.Client) -> None:
    body = {
        **ask(thinking="first the weather", text="calling"),
        "model": "deepseek-reasoner",
        "stream": True,
    }
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks_of(http, body)]
    assert deltas[0] == {"role": "assistant", "content": ""}
    reasoning = "".join(
        delta["reasoning_content"] for delta in deltas if "reasoning_content" in delta
    )
    assert reasoning == "first the weather"
    assert "".join(delta.get("content") or "" for delta in deltas) == "calling"


def test_the_usage_chunk_of_a_stream(http: httpx.Client) -> None:
    body = {
        **ask(input=20, cache_read=5),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    chunks = chunks_of(http, body)
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["prompt_cache_hit_tokens"] == 5


@pytest.mark.parametrize(
    ("fault", "status", "type_", "code"),
    [
        ("429", 429, "rate_limit_error", "rate_limit_exceeded"),
        ("unauthorized", 401, "authentication_error", "invalid_request_error"),
        ("500", 500, "server_error", "server_error"),
        ("529", 503, "server_error", "server_error"),
    ],
)
def test_errors_in_the_providers_format(
    http: httpx.Client, fault: str, status: int, type_: str, code: str
) -> None:
    response = http.post(PATH, json=ask(fault=fault, retry_after=0))
    assert response.status_code == status
    error = response.json()["error"]
    assert (error["type"], error["code"]) == (type_, code)


def test_a_rate_limit_carries_retry_after(http: httpx.Client) -> None:
    response = http.post(PATH, json=ask(fault="429", retry_after=7))
    assert response.headers["retry-after"] == "7"


def test_a_content_filter_is_a_finish_reason(http: httpx.Client) -> None:
    choice = http.post(PATH, json=ask(fault="content_filter")).json()["choices"][0]
    assert choice["finish_reason"] == "content_filter"


def test_a_bad_directive_says_what_is_wrong(http: httpx.Client) -> None:
    response = http.post(PATH, json=ask(input=-1))
    assert response.status_code == 400
    error = response.json()["error"]
    assert "input" in error["message"]
    assert "body channel" in error["message"]


def test_a_cut_stream_ends_before_done(http: httpx.Client) -> None:
    body = {**ask(text="abcdefghijkl", fault="cut"), "stream": True}
    with pytest.raises(httpx.RemoteProtocolError):
        chunks_of(http, body)


def test_the_faults_of_the_connection(http: httpx.Client) -> None:
    with pytest.raises(httpx.TransportError):
        http.post(PATH, json=ask(fault="reset"))
    with pytest.raises(httpx.RemoteProtocolError):
        http.post(PATH, json=ask(fault="cut"))


def test_a_directive_may_travel_on_the_url_or_the_header(http: httpx.Client) -> None:
    plain = {"model": "deepseek-chat", "messages": [{"role": "user", "content": "hello"}]}
    by_query = http.post(f"{PATH}?stuntllm=input%3D7", json=plain)
    by_header = http.post(PATH, json=plain, headers={"x-stuntllm": "input=9"})
    assert by_query.json()["usage"]["prompt_tokens"] == 7
    assert by_header.json()["usage"]["prompt_tokens"] == 9


def test_openais_sdk_parses_the_answer(server_url: str) -> None:
    """No SDK of the provider's own exists; OpenAI's is what its documentation points at."""
    client = OpenAI(
        base_url=f"{server_url}/deepseek/v1", api_key="stuntllm-test-key", max_retries=0
    )
    try:
        completion = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": f"hello {marker(input=7, output=2)}"}],
        )
    finally:
        client.close()
    assert completion.choices[0].message.content == "ok"
    assert completion.usage is not None
    assert (completion.usage.prompt_tokens, completion.usage.completion_tokens) == (7, 2)
