"""The server's defaults: the `[defaults]` table of a configuration file, on every channel."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from openai import OpenAI
from websockets.sync.client import connect as socket_connect

from stuntllm.core.directives import DirectiveError
from stuntllm.server import build_app
from stuntllm.testing import Running, running

DEFAULTS = {"input": 100, "text": "pong"}
CHAT = "/v1/chat/completions"

ASKS = [
    (
        "openai",
        "/v1/chat/completions",
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
    ),
    (
        "anthropic",
        "/v1/messages",
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ),
    (
        "gemini",
        "/v1beta/models/gemini-2.5-pro:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    ),
]
"""A request to each of three protocols, carrying no directive on any channel."""

CHANNELS = [
    ("body", CHAT, None, '{"text": "own"}', "body"),
    ("path", "/stuntllm=text=own" + CHAT, None, None, "url"),
    ("query", CHAT + "?stuntllm=text%3Down", None, None, "url"),
    ("header", CHAT, {"x-stuntllm": "text=own"}, None, "header"),
]
"""The same directive, `text = own`, on each of the four places a request can carry one."""


def heard(protocol: str, answer: dict[str, Any]) -> tuple[str, int]:
    """What an answer said, and how many input tokens it counted."""
    if protocol == "openai":
        return answer["choices"][0]["message"]["content"], answer["usage"]["prompt_tokens"]
    if protocol == "anthropic":
        return answer["content"][0]["text"], answer["usage"]["input_tokens"]
    assert protocol == "gemini"
    usage = answer["usageMetadata"]
    return answer["candidates"][0]["content"]["parts"][0]["text"], usage["promptTokenCount"]


def logged(mock: Running) -> list[tuple[str, str | None, int | None]]:
    """Each request of the log: its channel, the text and the input count it was answered with."""
    return [
        (entry["channel"], entry["directive"].get("text"), entry["directive"].get("input"))
        for entry in mock.requests()
    ]


@pytest.fixture
def mock() -> Iterator[Running]:
    with running(defaults=DEFAULTS) as started:
        yield started


def test_the_server_gives_its_defaults_to_every_codec() -> None:
    """A codec that resolves a directive with no server call in between, as a batch codec does
    for each of its lines, reads them from itself."""
    assert all(codec.defaults is None for codec in build_app().codecs)
    given = build_app(defaults=DEFAULTS)
    assert given.defaults == DEFAULTS
    assert all(codec.defaults == DEFAULTS for codec in given.codecs)


def test_a_mock_with_bad_defaults_says_so_before_it_starts() -> None:
    for bad in ({"nope": 1}, {"input": "many"}):
        with pytest.raises(DirectiveError, match="defaults channel"):
            running(defaults=bad)
        with pytest.raises(DirectiveError, match="defaults channel"):
            build_app(defaults=bad)


@pytest.mark.parametrize(("protocol", "path", "body"), ASKS)
def test_a_request_with_no_directive_gets_every_default(
    mock: Running, protocol: str, path: str, body: dict[str, Any]
) -> None:
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        answer = client.post(path, json=body)
    assert answer.status_code == 200
    assert heard(protocol, answer.json()) == ("pong", 100)
    assert logged(mock) == [("defaults", "pong", 100)]


@pytest.mark.parametrize(("channel", "path", "headers", "marker", "logged_as"), CHANNELS)
def test_a_request_s_own_directive_wins_key_by_key(
    mock: Running,
    channel: str,
    path: str,
    headers: dict[str, str] | None,
    marker: str | None,
    logged_as: str,
) -> None:
    """It names the text and not the input count: its text, and the default's count."""
    content = "hi" if marker is None else f"hi [[stuntllm:{marker}]]"
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": content}]}
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        answer = client.post(path, json=body, headers=headers)
    assert (channel, heard("openai", answer.json())) == (channel, ("own", 100))
    # The channel is the request's own: the defaults only filled a key in.
    assert logged(mock) == [(logged_as, "own", 100)]


def test_a_request_that_names_both_keys_gets_nothing_from_the_defaults(mock: Running) -> None:
    directive = '[[stuntllm:{"text": "own", "input": 7}]]'
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": f"hi {directive}"}]}
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        answer = client.post(CHAT, json=body)
    assert heard("openai", answer.json()) == ("own", 7)
    assert logged(mock) == [("body", "own", 7)]


def test_a_socket_event_with_no_directive_gets_the_defaults(mock: Running) -> None:
    address = urlsplit(mock.url)
    with socket_connect(
        f"ws://{address.hostname}:{address.port}/v1/realtime", proxy=None
    ) as socket:
        assert json.loads(socket.recv())["type"] == "session.created"
        socket.send(json.dumps({"type": "response.create"}))
        while True:
            event = json.loads(socket.recv())
            if event["type"] == "response.done":
                break
    assert event["response"]["usage"]["input_tokens"] == 100
    # The handshake is a request of its own, and it carried no directive either.
    assert logged(mock) == [("defaults", "pong", 100)] * 2


def test_a_socket_event_s_own_directive_wins_key_by_key(mock: Running) -> None:
    address = urlsplit(mock.url)
    with socket_connect(
        f"ws://{address.hostname}:{address.port}/v1/realtime?stuntllm=text%3Down",
        proxy=None,
    ) as socket:
        assert json.loads(socket.recv())["type"] == "session.created"
        socket.send(json.dumps({"type": "response.create"}))
        while True:
            event = json.loads(socket.recv())
            if event["type"] == "response.done":
                break
    assert event["response"]["usage"]["input_tokens"] == 100
    # The handshake carried it on the URL, so it is not one that got the defaults.
    assert logged(mock) == [("url", "own", 100)] * 2


def line(custom_id: str, directive: str | None = None) -> dict[str, Any]:
    content = "hi" if directive is None else f"hi [[stuntllm:{directive}]]"
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": content}]}
    return {"custom_id": custom_id, "method": "POST", "url": CHAT, "body": body}


def test_the_defaults_reach_the_lines_of_a_batch(mock: Running) -> None:
    """A line is answered with no request of its own, so nothing but the codec carries them."""
    gpt = OpenAI(base_url=mock.url + "/v1", api_key="stuntllm")
    lines = [line("plain"), line("own-input", '{"input": 7}'), line("own-text", '{"text": "own"}')]
    content = "".join(json.dumps(item) + "\n" for item in lines).encode()
    uploaded = gpt.files.create(
        file=("batch.jsonl", io.BytesIO(content), "application/jsonl"), purpose="batch"
    )
    batch = gpt.batches.create(input_file_id=uploaded.id, endpoint=CHAT, completion_window="24h")
    done = gpt.batches.retrieve(batch.id)
    assert done.status == "completed"
    assert done.usage.input_tokens == 207
    written = [
        json.loads(item)
        for item in gpt.files.content(done.output_file_id).text.splitlines()
        if item
    ]
    bodies = [item["response"]["body"] for item in written]
    assert [heard("openai", body) for body in bodies] == [
        ("pong", 100),
        ("pong", 7),
        ("own", 100),
    ]
