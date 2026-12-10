"""An image block in the reply: sent where the answer can carry one, left out where it cannot.

The directive `{"blocks": [{"type": "image"}, {"type": "text", "text": "kept"}]}` asks for a
picture and a line of text. The same directive goes to every text protocol: the ones whose
answer has no place for a picture answer with the text alone.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

Body = Callable[[str], dict[str, Any]]

MARK = '[[stuntllm:{"blocks": [{"type": "image"}, {"type": "text", "text": "kept"}]}]]'
"""A picture, then a line of text."""

SIGNED = {
    "Authorization": (
        "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "a1" * 32
    )
}
"""Bedrock wants a signed request before it looks at anything else."""


def anthropic(mark: str) -> dict[str, Any]:
    return {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": f"hi {mark}"}]}


def chat(mark: str) -> dict[str, Any]:
    return {"model": "m", "messages": [{"role": "user", "content": f"hi {mark}"}]}


def responses(mark: str) -> dict[str, Any]:
    return {"model": "m", "input": f"hi {mark}"}


def converse(mark: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": [{"text": f"hi {mark}"}]}]}


def invoke(mark: str) -> dict[str, Any]:
    return {"max_tokens": 16, "messages": [{"role": "user", "content": f"hi {mark}"}]}


WITHOUT_A_PLACE: list[tuple[str, Body, dict[str, str]]] = [
    ("/v1/messages", anthropic, {}),
    ("/v1/chat/completions", chat, {}),
    ("/v1/responses", responses, {}),
    ("/model/test/converse", converse, SIGNED),
    ("/model/test/invoke", invoke, SIGNED),
]
"""The text protocols of phase 1: none of their answers carries a picture."""


@pytest.mark.parametrize(("path", "body_of", "headers"), WITHOUT_A_PLACE)
def test_the_text_is_answered_and_the_picture_left_out(
    http: httpx.Client, path: str, body_of: Body, headers: dict[str, str]
) -> None:
    response = http.post(path, json=body_of(MARK), headers=headers)
    assert response.status_code == 200, response.text
    assert "kept" in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_a_stream_is_not_cut_short_by_the_picture(http: httpx.Client, stream: bool) -> None:
    body = chat(MARK) | {"stream": stream}
    text = http.post("/v1/chat/completions", json=body).text
    assert "kept" in text
    if stream:
        assert text.rstrip().endswith("data: [DONE]")


def test_the_log_keeps_the_blocks_as_the_test_wrote_them(http: httpx.Client) -> None:
    http.post("/v1/chat/completions", json=chat(MARK) | {"stream": True})
    (entry,) = http.get("/stuntllm/requests").json()["requests"]
    assert entry["directive"]["blocks"] == [
        {"type": "image"},
        {"type": "text", "text": "kept"},
    ]
    assert entry["status"] == 200
