"""A lone surrogate, which JSON can write and UTF-8 cannot carry, is never a 500.

A test's own string that an answer would carry is refused, naming its key. What a request says
of itself and the answer repeats goes back as the JSON escape it came as.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI
from websockets.sync.client import connect

from stuntllm.core.directives import DirectiveError
from stuntllm.testing import running

LONE = "a\ud800"

DIRECTIVES: list[tuple[dict[str, Any], str]] = [
    ({"text": LONE}, "text"),
    ({"thinking": LONE}, "thinking"),
    ({"tool_calls": [{"name": LONE}]}, "tool_calls.0.name"),
    ({"tool_calls": [{"name": "f", "input": {"k": [{"x": LONE}]}}]}, "tool_calls.0.input"),
    ({"tool_calls": [{"name": "f", "input": {LONE: 1}}]}, "tool_calls.0.input"),
    ({"blocks": [{"type": "text", "text": LONE}]}, "blocks.0.text.text"),
    ({"blocks": [{"type": "thinking", "text": LONE}]}, "blocks.0.thinking.text"),
    ({"blocks": [{"type": "tool_call", "name": LONE}]}, "blocks.0.tool_call.name"),
    ({"job_error": LONE}, "job_error"),
    ({"iterations": [{"type": "advisor_message", "model": LONE}]}, "iterations.0.model"),
    ({"decision": {"choice": LONE}}, "decision.choice"),
    ({"decision": {"probabilities": {LONE: 1}}}, "decision.probabilities"),
    ({"decision": {"questions": {LONE: {"noul": 1}}}}, "decision.questions"),
    ({"rate_limits": {"requests": {"remaining": LONE}}}, "rate_limits.requests.remaining"),
    ({"rate_limits": {"requests": {"reset": "\u2192"}}}, "rate_limits.requests.reset"),
    ({"rate_limits": {"tokens": {"limit": "1\r\nx: y"}}}, "rate_limits.tokens.limit"),
]


def chat(content: str, **more: Any) -> dict[str, Any]:
    return {"model": "gpt-test", "messages": [{"role": "user", "content": content}], **more}


@pytest.mark.parametrize(("directive", "key"), DIRECTIVES)
@pytest.mark.parametrize("stream", [False, True])
def test_a_directives_string_is_refused_by_key(
    server_url: str, directive: dict[str, Any], key: str, stream: bool
) -> None:
    client = OpenAI(base_url=f"{server_url}/v1", api_key="stuntllm-test-key", max_retries=0)
    with pytest.raises(openai.BadRequestError) as raised:
        client.chat.completions.create(
            model="gpt-test",
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
            extra_headers={"x-stuntllm": json.dumps(directive)},
        )
    assert key in raised.value.message
    assert "_header" not in raised.value.message


@pytest.mark.parametrize("channel", ["query", "path", "list"])
def test_the_url_channels_refuse_it_too(server_url: str, channel: str) -> None:
    path, params, headers = "/v1/chat/completions", None, {}
    directive = '{"text":"a\\ud800"}'
    if channel == "query":
        params = {"stuntllm": directive}
    elif channel == "path":
        path = "/stuntllm=%7B%22text%22:%22a%5Cud800%22%7D" + path
    else:
        headers = {"x-stuntllm": 'text="a\\ud800"'}
    with httpx.Client(base_url=server_url) as client:
        answer = client.post(path, params=params, headers=headers, json=chat("hi"))
    assert answer.status_code == 400
    assert "text: " in answer.json()["error"]["message"]


def test_the_defaults_refuse_it_where_they_are_given() -> None:
    with pytest.raises(DirectiveError, match="lone surrogate"):
        running(defaults={"text": LONE})


# What a request says of itself, sent as raw JSON: no SDK can write a lone surrogate.


def send(url: str, path: str, body: object, **headers: str) -> httpx.Response:
    with httpx.Client(base_url=url, timeout=15) as client:
        return client.post(
            path,
            content=json.dumps(body).encode(),
            headers={"content-type": "application/json", **headers},
        )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {**chat(LONE), "model": LONE}),
        ("/v1/responses", {"model": LONE, "input": LONE, "instructions": LONE}),
        (
            "/v1/messages",
            {**chat(LONE, max_tokens=9), "model": LONE, "system": LONE},
        ),
    ],
)
def test_a_requests_own_string_is_echoed(
    server_url: str, path: str, body: dict[str, Any], stream: bool
) -> None:
    answer = send(server_url, path, {**body, "stream": stream})
    assert answer.status_code == 200
    assert "\\ud800" in answer.text


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/embeddings", {"model": "m", "input": [LONE]}),
        ("/v1/embeddings", {"model": LONE, "input": "hi"}),
        ("/v1/rerank", {"model": "m", "query": "q", "documents": [LONE]}),
        ("/v1/images/generations", {"model": "gpt-image-1", "prompt": LONE}),
    ],
)
def test_a_prompt_that_holds_one_is_counted(server_url: str, path: str, body: object) -> None:
    assert send(server_url, path, body).status_code == 200


def test_a_stored_response_that_echoes_one_is_retrieved(server_url: str) -> None:
    created = send(server_url, "/v1/responses", {"model": LONE, "input": "hi"}).json()
    kept = httpx.get(f"{server_url}/v1/responses/{created['id']}")
    assert kept.status_code == 200
    assert kept.json() == created


def test_a_batch_that_echoes_one_is_read(server_url: str) -> None:
    requests = [{"custom_id": LONE, "params": {**chat("hi", max_tokens=9), "model": LONE}}]
    batch = send(server_url, "/v1/messages/batches", {"requests": requests}).json()
    with httpx.Client(base_url=server_url) as client:
        assert client.get(f"/v1/messages/batches/{batch['id']}").status_code == 200
        results = client.get(f"/v1/messages/batches/{batch['id']}/results")
    assert results.status_code == 200
    assert json.loads(results.text)["custom_id"] == LONE


def test_a_realtime_conversation_refuses_and_echoes_as_http_does(server_url: str) -> None:
    url = server_url.replace("http", "ws") + "/v1/realtime?model=gpt-test"
    create = {"type": "response.create", "response": {"metadata": {"k": LONE}}}
    with connect(url) as socket:
        socket.recv()  # session.created
        socket.send(json.dumps(create))
        while (event := json.loads(socket.recv(timeout=5)))["type"] != "response.done":
            pass
    assert event["response"]["metadata"] == {"k": LONE}
    with connect(url, additional_headers={"x-stuntllm": json.dumps({"text": LONE})}) as socket:
        refused = json.loads(socket.recv(timeout=5))
        while refused["type"] == "session.created":
            socket.send(json.dumps({"type": "response.create"}))
            refused = json.loads(socket.recv(timeout=5))
    assert refused["type"] == "error"
    assert "text: " in refused["error"]["message"]
