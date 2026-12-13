"""The LiteLLM proxy process against the mocked upstream: the layers a library call skips.

Pinned on LiteLLM 1.113.2, each against the version named by the run. The compatibility
suite pins `litellm.completion()` — the adapters. The proxy runs more than the adapters:
the config and its parsing, the callback registry, the auth layer, the router's deployment
choice, and the `/v1` routes. A gateway's hooks live on those layers, so this file pins
the layers themselves, and the behavior a hook exists to change.

The proxy is a real process; see `stuntllm.tests.proxy_harness`. Its answers are read as
plain HTTP, its upstream side from the mock's request log — the same two probes as the
library suite.
"""

from __future__ import annotations

import importlib.metadata
import json

from stuntllm.tests.litellm_compat import upstream

# the helper above, and the import skip: no `litellm` installed skips this file

KEY = "sk-proxy-test-key"
"""The proxy's master key, the harness's own."""


def test_a_call_without_a_key_is_an_auth_error(proxy) -> None:
    """The auth layer answers before any routing. From LiteLLM 1.110 it is a clean 401 of
    the `auth_error` type, whatever the deployment behind it would have said. On the 1.108
    line — the long-term-support line older fleets still run — the same request crashes
    the auth layer into a bare 500: the version comparison below keeps both columns
    honest, and an upgrade across the boundary shows here (observed on 1.108.30 and
    1.113.2)."""
    answer = proxy.post(
        "/v1/chat/completions",
        key=None,
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
    )
    line = tuple(int(part) for part in importlib.metadata.version("litellm").split(".")[:2])
    if line < (1, 110):
        assert answer.status_code == 500
        assert answer.text == "Internal Server Error"
        return
    assert answer.status_code == 401
    assert answer.json()["error"] == {
        "message": "Authentication Error, No api key passed in.",
        "type": "auth_error",
        "param": None,
        "code": "401",
    }


def test_an_unknown_model_is_a_400_that_names_the_model(proxy) -> None:
    """A model the config does not list is the router's own `invalid_request_error`, status
    400 — not a 404 — and the message carries the name that missed (LiteLLM 1.113.2)."""
    answer = proxy.post(
        "/v1/chat/completions",
        json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert answer.status_code == 400
    error = answer.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "model=nope" in error["message"]


def test_a_chat_completion_reaches_the_mock_and_comes_back_whole(proxy) -> None:
    """The whole round trip: the body the client sent goes upstream as it was, directive
    marker included, and the mock's scripted answer and usage reach the client with the
    proxy's own fingerprints on the id (LiteLLM 1.113.2)."""
    messages = [
        {
            "role": "user",
            "content": 'hi [[stuntllm:{"input": 111, "output": 22, "text": "Hello via proxy!"}]]',
        }
    ]
    answer = proxy.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": messages})
    assert answer.status_code == 200
    body = answer.json()
    assert body["choices"][0]["message"]["content"] == "Hello via proxy!"
    assert body["usage"]["prompt_tokens"] == 111
    assert body["usage"]["completion_tokens"] == 22
    assert body["id"].startswith("chatcmpl-")
    assert upstream(proxy.mock, "chat/completions") == {"model": "gpt-4o", "messages": messages}


def test_the_messages_route_passes_the_anthropic_body_verbatim(proxy) -> None:
    """The native Anthropic route forwards the Messages API shape as it arrived — model,
    `max_tokens`, and the `stream` the proxy adds — and hands the Anthropic answer back
    with its usage fields intact (LiteLLM 1.113.2)."""
    messages = [
        {"role": "user", "content": 'hi [[stuntllm:{"input": 55, "text": "native route"}]]'}
    ]
    answer = proxy.post(
        "/v1/messages",
        headers={"anthropic-version": "2023-06-01"},
        json={"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": messages},
    )
    assert answer.status_code == 200
    body = answer.json()
    assert body["content"] == [{"type": "text", "text": "native route"}]
    assert body["stop_reason"] == "end_turn"
    assert body["usage"]["input_tokens"] == 55
    assert body["usage"]["output_tokens"] == 5
    assert upstream(proxy.mock, "messages") == {
        "model": "claude-sonnet-4-5",
        "messages": messages,
        "max_tokens": 64,
        "stream": False,
    }


def test_a_stream_is_server_sent_events_ended_by_done(proxy) -> None:
    """A streamed answer arrives as `data:` events, the deltas joined making the whole
    text, the last chunk carrying `stop`, and a bare `data: [DONE]` closing it
    (LiteLLM 1.113.2)."""
    marker = 'hi [[stuntllm:{"input": 70, "output": 9, "text": "streamed piece"}]]'
    answer = proxy.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "stream": True,
            "messages": [{"role": "user", "content": marker}],
        },
    )
    assert answer.status_code == 200
    events = [
        line.removeprefix("data: ").strip()
        for line in answer.text.splitlines()
        if line.startswith("data:")
    ]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    deltas = [chunk["choices"][0]["delta"].get("content", "") for chunk in chunks]
    assert "".join(deltas) == "streamed piece"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_an_upstream_fault_keeps_the_status_and_tries_no_fallback(proxy) -> None:
    """A 500 from upstream comes out a 500 of the proxy's own error shape, its message
    saying no fallback was tried — and with retries off, exactly one request went upstream
    (LiteLLM 1.113.2)."""
    answer = proxy.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": 'hi [[stuntllm:{"fault": "500"}]]'}],
        },
    )
    assert answer.status_code == 500
    error = answer.json()["error"]
    assert error["type"] == "internal_server_error"
    assert error["code"] == "500"
    assert "No fallback was attempted" in error["message"]
    calls = [entry for entry in proxy.mock.requests() if "chat/completions" in entry["path"]]
    assert len(calls) == 1


def test_the_models_route_lists_the_configured_groups(proxy) -> None:
    """`/v1/models` is the config read back: the groups, in the order the config lists
    them, with the cost map's limits beside each (LiteLLM 1.113.2)."""
    answer = proxy.get("/v1/models")
    assert answer.status_code == 200
    assert [model["id"] for model in answer.json()["data"]] == ["gpt-4o", "claude-sonnet-4-5"]


def test_a_fully_blocked_group_is_refused_in_the_router(proxy_cases) -> None:
    """A group whose only deployment is `blocked` gets litellm's own 403, straight from
    the router, before any deployment is picked: no request reaches the upstream at all
    (LiteLLM 1.113.2). A gateway that promises a different answer — an offline 404 that
    says why, say — mounts a callback to rewrite exactly this, and this pin is the shape
    being rewritten: when an upgrade changes it, the gateway's rewrite owes a new look."""
    answer = proxy_cases.post(
        "/v1/chat/completions",
        json={"model": "blocked-group", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert answer.status_code == 403
    error = answer.json()["error"]
    assert error["type"] == "permission_error"
    assert "Model is blocked" in error["message"]
    assert proxy_cases.mock.requests() == []


def test_a_callback_from_the_config_runs_before_the_request_leaves(proxy_cases) -> None:
    """A callback the config names by module path is loaded and its pre-call hook runs:
    the request the upstream receives is the one the hook left behind, system message
    stamped in front (LiteLLM 1.113.2). This is the mount a gateway's own guards —
    cache breakpoints, message reshaping — stand on."""
    answer = proxy_cases.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert answer.status_code == 200
    messages = upstream(proxy_cases.mock, "chat/completions")["messages"]
    assert messages[0] == {"role": "system", "content": "stamped"}
    assert messages[1] == {"role": "user", "content": "hi"}
