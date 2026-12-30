"""Claude on Vertex AI: `rawPredict` and `streamRawPredict`, answered as Anthropic answers.

The request is Anthropic's Messages body, the model in the path and an `anthropic_version` in
the body, and the answer is Anthropic's. The mock stands in for a `vertex` provider to serve
it, as a configuration would declare one.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import anthropic
import httpx
import pytest
from anthropic import AnthropicVertex

from stuntllm.testing import Running, running

PROVIDERS = {
    "vertex": {
        "prefix": "vertex",
        "protocols": ["vertex_ai"],
        "models": {
            # The id is what the path carries, as a client of Vertex AI writes it.
            "claude-sonnet-4-5@default": {
                "aliases": ["claude-sonnet-4-5"],
                "rules": ["anthropic-thinking-budget"],
            },
            "gemini-test": {},
        },
    }
}
RAW_PREDICT = (
    "/vertex/v1/projects/stuntllm-tests/locations/us-central1/publishers/anthropic/models/"
    "{model}:rawPredict"
)
STREAM_RAW_PREDICT = RAW_PREDICT.removesuffix("rawPredict") + "streamRawPredict"


@pytest.fixture
def mock() -> Iterator[Running]:
    with running(providers=PROVIDERS) as started:
        yield started


def body(**more: Any) -> dict[str, Any]:
    return {
        "anthropic_version": "vertex-2023-10-16",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hello"}],
        **more,
    }


def test_raw_predict_answers_anthropics_message(mock: Running) -> None:
    with httpx.Client(base_url=mock.url, timeout=15) as client:
        answer = client.post(RAW_PREDICT.format(model="claude-sonnet-4-5@default"), json=body())
        alias = client.post(RAW_PREDICT.format(model="claude-sonnet-4-5"), json=body())
    assert answer.status_code == 200
    message = answer.json()
    assert (message["type"], message["role"], message["stop_reason"]) == (
        "message",
        "assistant",
        "max_tokens",
    )
    assert message["content"][0]["type"] == "text"
    assert message["usage"]["output_tokens"] == 64
    assert answer.headers["request-id"].startswith("req_")
    assert alias.status_code == 200
    entries = mock.requests(label="vertex")
    assert [(entry["protocol"], entry["provider"], entry["model"]) for entry in entries] == [
        ("vertex_ai", "vertex", "claude-sonnet-4-5@default"),
        ("vertex_ai", "vertex", "claude-sonnet-4-5"),
    ]
    assert entries[0]["answer"]["text"] == message["content"][0]["text"]


def test_the_endpoint_path_without_a_project_is_served_too(mock: Running) -> None:
    path = "/vertex/v1/publishers/anthropic/models/claude-sonnet-4-5@default:rawPredict"
    with httpx.Client(base_url=mock.url, timeout=15) as client:
        answer = client.post(path, json=body())
    assert answer.status_code == 200
    assert answer.json()["type"] == "message"


def test_stream_raw_predict_is_anthropics_event_stream(mock: Running) -> None:
    with httpx.Client(base_url=mock.url, timeout=15) as client:
        whole = client.post(RAW_PREDICT.format(model="claude-sonnet-4-5@default"), json=body())
        with client.stream(
            "POST", STREAM_RAW_PREDICT.format(model="claude-sonnet-4-5@default"), json=body()
        ) as stream:
            assert stream.status_code == 200
            assert stream.headers["content-type"].startswith("text/event-stream")
            lines = [line for line in stream.iter_lines() if line]
    events = [line[len("event: ") :] for line in lines if line.startswith("event: ")]
    assert events[0] == "message_start"
    assert events[-1] == "message_stop"
    assert "content_block_delta" in events
    deltas = [
        json.loads(line[len("data: ") :])["delta"]["text"]
        for line in lines
        if line.startswith("data: ") and '"text_delta"' in line
    ]
    # The stream says what the whole answer says, as on the Messages API.
    assert "".join(deltas) == whole.json()["content"][0]["text"]


def test_thinking_and_the_anthropic_rules_apply_through_the_vertex_route(mock: Running) -> None:
    thinking = {"type": "enabled", "budget_tokens": 1024}
    with httpx.Client(base_url=mock.url, timeout=15) as client:
        on = client.post(
            RAW_PREDICT.format(model="claude-sonnet-4-5@default"),
            json=body(max_tokens=4096, thinking=thinking),
        )
        refused = client.post(
            RAW_PREDICT.format(model="claude-sonnet-4-5@default"), json=body(thinking=thinking)
        )
        unversioned = client.post(
            RAW_PREDICT.format(model="claude-sonnet-4-5@default"),
            json={key: value for key, value in body().items() if key != "anthropic_version"},
        )
    assert [block["type"] for block in on.json()["content"]] == ["thinking", "text"]
    assert on.json()["usage"]["output_tokens"] == 200
    # The vendor's own words, in the vendor's own error format, on Google's endpoint.
    assert refused.status_code == 400
    assert refused.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "`max_tokens` must be greater than `thinking.budget_tokens`.",
        },
    }
    assert unversioned.status_code == 400
    assert unversioned.json()["error"]["message"] == "anthropic_version: Field required"


def test_an_unknown_model_is_anthropics_not_found(mock: Running) -> None:
    with httpx.Client(base_url=mock.url, timeout=15) as client:
        answer = client.post(RAW_PREDICT.format(model="claude-nope@default"), json=body())
        # A Gemini model on the same mock is still answered Google's way.
        gemini = client.post(
            "/vertex/v1/projects/stuntllm-tests/locations/us-central1/publishers/google/models/"
            "gemini-test:generateContent",
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
    assert answer.status_code == 404
    assert answer.json() == {
        "type": "error",
        "error": {"type": "not_found_error", "message": "model: claude-nope@default"},
    }
    assert gemini.status_code == 200
    assert gemini.json()["candidates"][0]["content"]["parts"][0]["text"].endswith(".")


# --- errors, as Anthropic's Vertex client reads them ---


def vertex_client(url: str) -> AnthropicVertex:
    return AnthropicVertex(
        base_url=f"{url}/vertex/v1",
        region="us-central1",
        project_id="stuntllm-tests",
        access_token="stuntllm-test-token",
        max_retries=0,
    )


def scripted(**directive: Any) -> list[dict[str, str]]:
    return [{"role": "user", "content": "[[stuntllm:" + json.dumps(directive) + "]]"}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("fault", "status", "kind"),
    [
        ("invalid_request", 400, "invalid_request_error"),
        ("context_too_long", 400, "invalid_request_error"),
        ("server_error", 500, "api_error"),
        ("502", 502, "api_error"),
        ("overloaded", 529, "overloaded_error"),
        ("529", 529, "overloaded_error"),
    ],
)
def test_the_models_errors_are_anthropics(
    mock: Running, fault: str, status: int, kind: str, stream: bool
) -> None:
    with pytest.raises(anthropic.APIStatusError) as raised:
        vertex_client(mock.url).messages.create(
            model="claude-sonnet-4-5@default",
            max_tokens=64,
            messages=scripted(fault=fault, error_message="scripted"),  # type: ignore[arg-type]
            stream=stream,
        )
    assert (raised.value.status_code, raised.value.type) == (status, kind)
    assert raised.value.body == {"type": "error", "error": {"type": kind, "message": "scripted"}}
    assert str(raised.value.request_id).startswith("req_")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("fault", "status", "name", "raised_as"),
    [
        ("unauthorized", 401, "UNAUTHENTICATED", anthropic.AuthenticationError),
        ("rate_limit", 429, "RESOURCE_EXHAUSTED", anthropic.RateLimitError),
        ("usage_limit", 429, "RESOURCE_EXHAUSTED", anthropic.RateLimitError),
    ],
)
def test_the_platforms_errors_are_googles(
    mock: Running,
    fault: str,
    status: int,
    name: str,
    raised_as: type[anthropic.APIStatusError],
    stream: bool,
) -> None:
    with pytest.raises(raised_as) as raised:
        vertex_client(mock.url).messages.create(
            model="claude-sonnet-4-5@default",
            max_tokens=64,
            messages=scripted(fault=fault),  # type: ignore[arg-type]
            stream=stream,
        )
    body: Any = raised.value.body
    assert raised.value.status_code == status
    assert (body["error"]["code"], body["error"]["status"]) == (status, name)


def test_a_stream_that_breaks_ends_in_anthropics_error_event(mock: Running) -> None:
    stream = vertex_client(mock.url).messages.create(
        model="claude-sonnet-4-5@default",
        max_tokens=64,
        messages=scripted(fault="midstream"),  # type: ignore[arg-type]
        stream=True,
    )
    with pytest.raises(anthropic.APIStatusError) as raised:
        list(stream)
    assert raised.value.type == "overloaded_error"
