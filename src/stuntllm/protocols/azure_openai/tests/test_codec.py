"""azure_openai.codec: OpenAI's bodies on Azure's paths, read and written, without a server."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.protocols.azure_openai import shape
from stuntllm.protocols.azure_openai.codec import MISSING_API_VERSION, PATHS, AzureOpenAICodec
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.tests.helpers import collect, counter, parse_sse
from stuntllm.transports import samples

CODEC = AzureOpenAICodec()
DEPLOYMENT = "/openai/deployments/gpt-4o/"
V1 = "/openai/v1/"
QUERY = (("api-version", "2024-10-21"),)
HOST = ("host", "127.0.0.1:8000")
PNG = samples.image()
CHAT = {"messages": [{"role": "user", "content": "hello"}]}


def incoming(
    body: object = None,
    operation: str = "chat",
    *,
    v1: bool = False,
    query: tuple[tuple[str, str], ...] = QUERY,
    content: bytes | None = None,
    headers: tuple[tuple[str, str], ...] = (),
    params: dict[str, str] | None = None,
) -> IncomingRequest:
    path = (DEPLOYMENT if not v1 else V1) + PATHS[operation]
    if content is None:
        content = json.dumps(body).encode()
    return IncomingRequest(
        "POST",
        path,
        operation,
        params or {"deployment": "gpt-4o"},
        query,
        (HOST, *headers),
        content,
    )


def plan_for(
    request: IncomingRequest, directive: dict[str, Any] | None = None, **kw: Any
) -> ResponsePlan:
    """Parse `request` with the codec and build the plan for `directive`, as the server would."""
    description = CODEC.parse(request)
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY)
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
        **kw,
    )


def chat_plan(directive: dict[str, Any] | None = None, **body: Any) -> ResponsePlan:
    return plan_for(incoming({**CHAT, **body}), directive)


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan).body)


def form(operation: str, *parts: tuple[str, str, str, bytes]) -> IncomingRequest:
    """An `edits` or a transcription request as a multipart form."""
    body = b""
    for name, filename, content_type, content in parts:
        head = f'Content-Disposition: form-data; name="{name}"'
        head += f'; filename="{filename}"' if filename else ""
        if content_type:
            head += f"\r\nContent-Type: {content_type}"
        body += b"--b\r\n" + head.encode() + b"\r\n\r\n" + content + b"\r\n"
    return incoming(
        operation=operation,
        content=body + b"--b--\r\n",
        headers=(("content-type", "multipart/form-data; boundary=b"),),
    )


# --- routes and parsing ---


def test_routes() -> None:
    routes = CODEC.routes()
    assert Route("POST", "/openai/deployments/{deployment}/chat/completions", "chat") in routes
    assert Route("POST", "/openai/v1/chat/completions", "chat") in routes
    assert Route("POST", "/openai/deployments/{deployment}/audio/speech", "speech") in routes
    assert Route("POST", "/openai/v1/images/edits", "edits") in routes
    assert Route("POST", "/openai/responses", "responses") in routes
    assert len(routes) == 2 * len(PATHS) + 1
    assert CODEC.name == "azure_openai"
    named = {name for name, _, _ in CODEC.rate_limit_headers}
    assert "x-ratelimit-limit-images" in named


def test_a_deployment_names_the_model_when_the_body_does_not() -> None:
    description = CODEC.parse(incoming(CHAT))
    assert isinstance(description, RequestDescription)
    assert (description.model, description.operation) == ("gpt-4o", "chat")
    # On the v1 path the body names the deployment itself.
    named = CODEC.parse(incoming({**CHAT, "model": "my-deployment"}, v1=True))
    assert named.model == "my-deployment"


@pytest.mark.parametrize("query", [(), (("api-version", ""),)])
def test_a_request_without_an_api_version_is_refused(query: tuple[tuple[str, str], ...]) -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming(CHAT, query=query))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    assert "api-version" in caught.value.message


def test_a_marker_is_looked_for_where_chat_completions_looks_for_it() -> None:
    body = {**CHAT, "messages": [{"role": "user", "content": "hi [[stuntllm:{}]]"}]}
    description = CODEC.parse(incoming(body))
    assert description.body_markers[0] == "hi [[stuntllm:{}]]"


def test_an_edits_form_names_the_model_by_the_deployment() -> None:
    request = form(
        "edits",
        ("prompt", "", "", b"a shy robot"),
        ("image", "a.png", "image/png", PNG.data),
    )
    description = CODEC.parse(request)
    assert (description.model, description.operation) == ("gpt-4o", "edits")
    assert description.body_markers == ({"model": "gpt-4o", "prompt": "a shy robot"},)
    named = form(
        "edits",
        ("model", "", "", b"dall-e-3"),
        ("prompt", "", "", b"a shy robot"),
        ("image", "a.png", "image/png", PNG.data),
    )
    assert CODEC.parse(named).model == "dall-e-3", "a form may name its own model"


def test_a_transcription_names_the_model_by_the_deployment() -> None:
    request = form(
        "transcriptions",
        ("file", "clip.wav", "audio/wav", samples.audio("wav").data),
    )
    description = CODEC.parse(request)
    assert (description.model, description.operation) == ("gpt-4o", "transcriptions")


def test_a_request_that_cannot_be_read_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming("text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    with pytest.raises(RefusedError):
        CODEC.parse(
            incoming(
                operation="edits",
                content=b"{}",
                headers=(("content-type", "application/json"),),
            )
        )


# --- the chat completion ---


def test_a_completion_says_what_the_content_filters_decided() -> None:
    body = body_of(chat_plan({"text": "Hello!"}))
    assert list(body) == [
        "id",
        "object",
        "created",
        "model",
        "system_fingerprint",
        "choices",
        "usage",
        "prompt_filter_results",
    ]
    assert body["choices"][0]["content_filter_results"] == shape.SAFE
    assert body["prompt_filter_results"] == [
        {
            "prompt_index": 0,
            "content_filter_results": {
                **shape.SAFE,
                "jailbreak": {"filtered": False, "detected": False},
                "profanity": {"filtered": False, "detected": False},
            },
        }
    ]
    assert body["choices"][0]["message"]["content"] == "Hello!"
    assert body["model"] == "gpt-4o"


def test_the_filter_results_are_azure_objects_and_not_shared_between_answers() -> None:
    first = body_of(chat_plan())["choices"][0]["content_filter_results"]
    first["hate"]["filtered"] = True
    assert body_of(chat_plan())["choices"][0]["content_filter_results"] == shape.SAFE
    assert shape.SAFE["hate"]["filtered"] is False


def test_a_filtered_completion_is_cut_and_says_so() -> None:
    body = body_of(chat_plan({"fault": "content_filter"}))
    choice = body["choices"][0]
    assert (choice["finish_reason"], choice["message"]["content"]) == ("content_filter", None)
    decided = choice["content_filter_results"]
    assert decided["hate"] == {"filtered": True, "severity": "medium"}
    assert decided["sexual"]["filtered"] is True
    assert body["prompt_filter_results"][0]["content_filter_results"]["hate"]["filtered"] is True


def test_the_usage_is_openais() -> None:
    usage = body_of(chat_plan({"input": 1000, "output": 200, "cache_read": 300}))["usage"]
    assert usage["prompt_tokens"] == 1000
    assert usage["prompt_tokens_details"]["cached_tokens"] == 300


def test_the_headers_are_azure() -> None:
    plan = chat_plan()
    headers = dict(CODEC.encode(plan).headers)
    assert headers["x-request-id"] == plan.id
    assert headers["apim-request-id"] == plan.id
    assert headers["x-ms-region"] == "East US"
    assert headers["x-ratelimit-remaining-requests"] == "4999"


# --- the stream ---


def test_a_stream_names_the_filters_in_every_chunk_and_the_prompt_in_the_usage_chunk() -> None:
    plan = chat_plan({"text": "Hi"}, stream=True, stream_options={"include_usage": True})
    events = [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(plan))))]
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert chunks[-1]["choices"] == []
    assert "content_filter_results" not in chunks[-1]
    assert chunks[-1]["prompt_filter_results"][0]["prompt_index"] == 0
    assert all("content_filter_results" in chunk["choices"][0] for chunk in chunks[:-1])
    assert not any("prompt_filter_results" in chunk for chunk in chunks[:-1])


def test_a_stream_without_the_usage_chunk_carries_no_prompt_results() -> None:
    plan = chat_plan({"text": "Hi"}, stream=True)
    chunks = [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(plan))))][:-1]
    assert all("content_filter_results" in chunk["choices"][0] for chunk in chunks)
    assert not any("prompt_filter_results" in chunk for chunk in chunks)
    assert dict(CODEC.stream_headers(plan))["apim-request-id"] == plan.id


def test_the_in_stream_error_is_azure() -> None:
    frame = CODEC.stream_error(chat_plan(), ErrorKind.OVERLOADED, 2)
    assert parse_sse([frame])[0][1]["error"] == {
        "message": shape.MESSAGES[ErrorKind.OVERLOADED],
        "type": "server_error",
        "param": None,
        "code": "503",
    }


# --- the other operations: OpenAI's bodies with Azure's headers ---


def test_embeddings() -> None:
    plan = plan_for(incoming({"input": ["a", "b"]}, "embeddings"), {})
    response = CODEC.encode(plan)
    body = json.loads(response.body)
    assert [item["index"] for item in body["data"]] == [0, 1]
    assert body["model"] == "gpt-4o"
    assert dict(response.headers)["apim-request-id"] == plan.id


def test_responses() -> None:
    plan = plan_for(incoming({"input": "hello"}, "responses"), {"text": "Hi"})
    response = CODEC.encode(plan)
    body = json.loads(response.body)
    assert (body["object"], body["model"], body["status"]) == ("response", "gpt-4o", "completed")
    assert body["output"][0]["content"][0]["text"] == "Hi"
    assert dict(response.headers)["x-ms-region"] == "East US"


def test_a_filtered_response_is_incomplete_like_openais() -> None:
    body = body_of(plan_for(incoming({"input": "hello"}, "responses"), {"fault": "content_filter"}))
    assert (body["status"], body["incomplete_details"]) == (
        "incomplete",
        {"reason": "content_filter"},
    )


def test_images_answer_a_gpt_image_model_by_the_deployment_name() -> None:
    """The path names a GPT image model, so the answer is one of that family's."""
    request = incoming(
        {"prompt": "a shy robot"}, "generations", params={"deployment": "gpt-image-1"}
    )
    plan = plan_for(request, {"input": 12, "output": 30})
    response = CODEC.encode(plan)
    body = json.loads(response.body)
    assert body["data"][0]["b64_json"] == base64.b64encode(PNG.data).decode()
    assert body["usage"]["input_tokens"] == 12
    assert dict(response.headers)["x-ratelimit-remaining-images"] == "4"


def test_a_filtered_image_is_an_error() -> None:
    request = incoming(
        operation="generations", params={"deployment": "gpt-image-1"}, body={"prompt": "x"}
    )
    plan = plan_for(request, {"fault": "content_filter"})
    response = CODEC.encode(plan)
    assert (response.status, json.loads(response.body)["error"]["code"]) == (400, "content_filter")


def test_speech_is_a_sound_with_azure_headers() -> None:
    plan = plan_for(incoming({"input": "Hello", "voice": "alloy"}, "speech"), {})
    response = CODEC.encode(plan)
    assert response.body.startswith(b"ID3")
    assert dict(response.headers)["content-type"] == "audio/mpeg"
    assert dict(response.headers)["apim-request-id"] == plan.id


def test_a_streamed_sound_and_a_streamed_transcription() -> None:
    sound = plan_for(incoming({"input": "Hello", "stream_format": "audio"}, "speech"), {})
    assert b"".join(asyncio.run(collect(CODEC.stream(sound)))) == samples.audio("mp3").data
    request = form(
        "transcriptions",
        ("model", "", "", b"whisper-1"),
        ("stream", "", "", b"true"),
        ("file", "clip.wav", "audio/wav", samples.audio("wav").data),
    )
    transcript = plan_for(request, {"text": "Hello"})
    events = [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(transcript))))]
    assert events[-1]["type"] == "transcript.text.done"
    assert (
        dict(CODEC.stream_headers(transcript))["content-type"] == "text/event-stream; charset=utf-8"
    )


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "type_", "code", "param"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "invalid_request_error", "invalid_request", None),
        (ErrorKind.UNAUTHORIZED, 401, "invalid_request_error", "401", None),
        (
            ErrorKind.CONTEXT_TOO_LONG,
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "messages",
        ),
        (ErrorKind.RATE_LIMIT, 429, "rate_limit_error", "429", None),
        (ErrorKind.SERVER_ERROR, 500, "server_error", "500", None),
        (ErrorKind.OVERLOADED, 503, "server_error", "503", None),
        (ErrorKind.CONTENT_FILTER, 400, "invalid_request_error", "content_filter", "prompt"),
    ],
)
def test_errors_in_azures_format(
    kind: ErrorKind, status: int, type_: str, code: str, param: str | None
) -> None:
    response = CODEC.error(kind)
    assert response.status == status
    error = json.loads(response.body)["error"]
    assert (error["type"], error["code"], error["param"]) == (type_, code, param)
    assert error["message"]
    headers = dict(response.headers)
    assert headers["x-ms-error-code"] == code
    assert headers["apim-request-id"]


def test_an_error_may_carry_the_servers_own_text_status_and_retry_after() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, "input: invalid", status=422)
    assert (response.status, json.loads(response.body)["error"]["message"]) == (
        422,
        "input: invalid",
    )
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    headers = dict(limited.headers)
    assert headers["retry-after"] == "7"
    assert headers["x-ratelimit-remaining-requests"] == "0"
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503


def test_a_request_without_an_api_version_has_an_error_code_of_its_own() -> None:
    response = CODEC.error(ErrorKind.INVALID_REQUEST, MISSING_API_VERSION)
    error = json.loads(response.body)["error"]
    assert error["message"] == MISSING_API_VERSION
    assert (error["code"], dict(response.headers)["x-ms-error-code"]) == (
        shape.MISSING_API_VERSION_CODE,
        shape.MISSING_API_VERSION_CODE,
    )
