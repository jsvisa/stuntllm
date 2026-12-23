"""A picture in the prompt, on every text protocol.

Every text codec parses a multimodal request that carries a picture, and the request log keeps
the picture by its size and its type: never one byte of it. Each protocol is asked in its own
shape, first over plain HTTP, then through its official SDK.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from stuntllm.transports import samples

PICTURE = samples.image("png")
CARRIED = base64.b64encode(PICTURE.data).decode()
DATA_URL = f"data:{PICTURE.content_type};base64,{CARRIED}"
QUESTION = "what is in this picture?"
MARK = "[[stuntllm:{}]]"

Body = Callable[[str], dict[str, Any]]
SIGNED = {
    "Authorization": (
        "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "a1" * 32
    )
}


def anthropic(mark: str) -> dict[str, Any]:
    return {
        "model": "claude-test",
        "max_tokens": 16,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": PICTURE.content_type,
                            "data": CARRIED,
                        },
                    },
                    {"type": "text", "text": f"{QUESTION} {mark}"},
                ],
            }
        ],
    }


def chat(mark: str) -> dict[str, Any]:
    return {
        "model": "gpt-test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": DATA_URL}},
                    {"type": "text", "text": f"{QUESTION} {mark}"},
                ],
            }
        ],
    }


def responses(mark: str) -> dict[str, Any]:
    return {
        "model": "gpt-test",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": DATA_URL},
                    {"type": "input_text", "text": f"{QUESTION} {mark}"},
                ],
            }
        ],
    }


def converse(mark: str) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"image": {"format": "png", "source": {"bytes": CARRIED}}},
                    {"text": f"{QUESTION} {mark}"},
                ],
            }
        ]
    }


def invoke(mark: str) -> dict[str, Any]:
    body = anthropic(mark)
    body.pop("model")
    return {"anthropic_version": "bedrock-2023-05-31", **body}


def google(mark: str) -> dict[str, Any]:
    return {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": PICTURE.content_type, "data": CARRIED}},
                    {"text": f"{QUESTION} {mark}"},
                ],
            }
        ]
    }


VERTEX = "/v1/projects/stuntllm-tests/locations/us-central1/publishers/google/models"

SHAPES: list[tuple[str, str, Body, dict[str, str]]] = [
    ("anthropic", "/v1/messages", anthropic, {}),
    ("chat", "/v1/chat/completions", chat, {}),
    ("responses", "/v1/responses", responses, {}),
    ("converse", "/model/test/converse", converse, SIGNED),
    ("invoke", "/model/test/invoke", invoke, SIGNED),
    ("azure", "/openai/deployments/dep/chat/completions?api-version=2024-10-21", chat, {}),
    ("compatible", "/deepseek/chat/completions", chat, {}),
    ("gemini", "/v1beta/models/gemini-test:generateContent", google, {}),
    ("vertex", f"{VERTEX}/gemini-test:generateContent", google, {}),
]


@pytest.mark.parametrize(("name", "path", "body_of", "headers"), SHAPES, ids=[s[0] for s in SHAPES])
def test_every_text_protocol_parses_a_picture_and_logs_none_of_its_bytes(
    http: httpx.Client, name: str, path: str, body_of: Body, headers: dict[str, str]
) -> None:
    response = http.post(
        path, json=body_of(MARK.format(json.dumps({"tag": name}))), headers=headers
    )
    assert response.status_code == 200, response.text
    assert "ok" in response.text
    entries = http.get("/stuntllm/requests", params={"tag": name}).json()["requests"]
    assert len(entries) == 1
    assert described_well(entries[0])


def described_well(entry: dict[str, Any]) -> bool:
    """The log entry says what the picture is and holds no byte of it."""
    dumped = json.dumps(entry)
    assert CARRIED not in dumped
    assert PICTURE.data.decode("latin-1") not in dumped
    assert json.dumps(entry["body"]).count(str(PICTURE.size)) == 1, "the picture's size, once"
    assert '"image/png"' in dumped
    return True


def test_a_picture_by_url_is_logged_as_the_url(http: httpx.Client) -> None:
    """Nothing is carried, so there are no bytes to leave out: the reference stays as it is."""
    url = "https://example.invalid/a-picture.png"
    body = chat(MARK.format(json.dumps({"tag": "by url"})))
    body["messages"][0]["content"][0] = {"type": "image_url", "image_url": {"url": url}}
    assert http.post("/v1/chat/completions", json=body).status_code == 200
    (entry,) = http.get("/stuntllm/requests", params={"tag": "by url"}).json()["requests"]
    assert entry["body"]["messages"][0]["content"][0]["image_url"]["url"] == url


# --- through the official SDKs, in what each of them sends ---


def logged(http: httpx.Client, tag: str) -> dict[str, Any]:
    (entry,) = http.get("/stuntllm/requests", params={"tag": tag}).json()["requests"]
    assert described_well(entry)
    return entry["body"]


def test_through_anthropics_sdk(anthropic_client: Any, http: httpx.Client) -> None:
    message = anthropic_client.messages.create(
        model="claude-test",
        max_tokens=16,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": PICTURE.content_type,
                            "data": CARRIED,
                        },
                    },
                    {
                        "type": "text",
                        "text": f"{QUESTION} {MARK.format(json.dumps({'tag': 'sdk'}))}",
                    },
                ],
            }
        ],
    )
    assert message.content[0].text == "ok"  # type: ignore[union-attr]
    block = logged(http, "sdk")["messages"][0]["content"][0]
    assert block == {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": {"content_type": "image/png", "size": PICTURE.size},
        },
    }


def test_through_openais_sdk(openai_client: Any, http: httpx.Client) -> None:
    content: list[Any] = [
        {"type": "image_url", "image_url": {"url": DATA_URL}},
        {"type": "text", "text": f"{QUESTION} {MARK.format(json.dumps({'tag': 'openai'}))}"},
    ]
    completion = openai_client.chat.completions.create(
        model="gpt-test", messages=[{"role": "user", "content": content}]
    )
    assert completion.choices[0].message.content == "ok"
    assert logged(http, "openai")["messages"][0]["content"][0]["image_url"]["url"] == {
        "content_type": "image/png",
        "size": PICTURE.size,
    }

    http.post("/stuntllm/reset")
    item = openai_client.responses.create(
        model="gpt-test",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": DATA_URL},
                    {
                        "type": "input_text",
                        "text": f"{QUESTION} {MARK.format(json.dumps({'tag': 'openai'}))}",
                    },
                ],
            }
        ],
    )
    assert item.output_text == "ok"
    assert logged(http, "openai")["input"][0]["content"][0]["image_url"] == {
        "content_type": "image/png",
        "size": PICTURE.size,
    }


def test_through_boto3(bedrock: Any, http: httpx.Client) -> None:
    mark = MARK.format(json.dumps({"tag": "boto3"}))
    bedrock.converse(
        modelId="test",
        messages=[
            {
                "role": "user",
                "content": [
                    {"image": {"format": "png", "source": {"bytes": PICTURE.data}}},
                    {"text": f"{QUESTION} {mark}"},
                ],
            }
        ],
    )
    image = logged(http, "boto3")["messages"][0]["content"][0]["image"]
    assert image == {
        "format": "png",
        "source": {"bytes": {"content_type": "image/png", "size": PICTURE.size}},
    }

    http.post("/stuntllm/reset")
    bedrock.invoke_model(modelId="test", body=json.dumps(invoke(mark)).encode())
    assert logged(http, "boto3")["messages"][0]["content"][0]["type"] == "image"


def test_through_googles_sdk(gemini_client: Any, vertex_client: Any, http: httpx.Client) -> None:
    from google.genai import types

    for client, tag, protocol in (
        (gemini_client, "google", "gemini"),
        (vertex_client, "google", "vertex_ai"),
    ):
        http.post("/stuntllm/reset")
        response = client.models.generate_content(
            model="gemini-test",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=PICTURE.data, mime_type=PICTURE.content_type),
                        types.Part(text=f"{QUESTION} {MARK.format(json.dumps({'tag': tag}))}"),
                    ],
                )
            ],
        )
        assert response.text == "ok"
        # The SDK writes the field's name in snake case where the API writes `mimeType`.
        inline = logged(http, tag)["contents"][0]["parts"][0]["inlineData"]
        assert inline["data"] == {"content_type": "image/png", "size": PICTURE.size}
        assert [value for key, value in inline.items() if key != "data"] == ["image/png"]
        entry = http.get("/stuntllm/requests", params={"tag": tag}).json()["requests"][0]
        assert entry["protocol"] == protocol
