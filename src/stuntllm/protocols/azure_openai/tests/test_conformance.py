"""The official OpenAI SDK, as Azure's client: an answer is right only if the SDK parses it."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import openai
import pytest
from openai import AzureOpenAI

from stuntllm.transports import samples

DEPLOYMENT = "gpt-4o"
API_VERSION = "2024-10-21"
TEST_KEY = "stuntllm-test-key"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> list[dict[str, Any]]:
    return [{"role": "user", "content": f"hello {marker(**directive)}"}]


def azure(server_url: str, **options: Any) -> AzureOpenAI:
    """The SDK's Azure client: an endpoint, a key in the `api-key` header, an API version."""
    return AzureOpenAI(
        azure_endpoint=server_url,
        api_key=TEST_KEY,
        api_version=API_VERSION,
        max_retries=0,
        timeout=15.0,
        **options,
    )


@pytest.fixture
def azure_client(server_url: str) -> Any:
    client = azure(server_url)
    try:
        yield client
    finally:
        client.close()


def stream_body(http: httpx.Client, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    """The chunks of a stream as they are on the wire; the SDK keeps what its models lack."""
    with http.stream("POST", path, json=body) as response:
        response.raise_for_status()
        text = "".join(response.iter_text())
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


def test_a_chat_completion_on_the_deployment_path(
    azure_client: AzureOpenAI, http: httpx.Client
) -> None:
    completion = azure_client.chat.completions.create(
        model=DEPLOYMENT, messages=ask(text="Hello!", input=7, output=2, tag="azure")
    )
    assert completion.model == DEPLOYMENT
    assert completion.choices[0].message.content == "Hello!"
    assert completion.usage is not None
    assert (completion.usage.prompt_tokens, completion.usage.completion_tokens) == (7, 2)
    entry = http.get("/stuntllm/requests", params={"tag": "azure"}).json()["requests"][0]
    assert (entry["protocol"], entry["path"]) == (
        "azure_openai",
        f"/openai/deployments/{DEPLOYMENT}/chat/completions",
    )
    assert entry["headers"]["api-key"] == "<redacted>"


def test_the_key_never_reaches_the_log(azure_client: AzureOpenAI, http: httpx.Client) -> None:
    azure_client.chat.completions.create(model=DEPLOYMENT, messages=ask(tag="key"))
    text = http.get("/stuntllm/requests").text
    assert TEST_KEY not in text


def test_the_answer_says_what_the_content_filters_decided(http: httpx.Client) -> None:
    body = {"messages": ask(text="Hello!")}
    completion = http.post(
        f"/openai/deployments/{DEPLOYMENT}/chat/completions?api-version={API_VERSION}", json=body
    ).json()
    assert completion["prompt_filter_results"][0]["prompt_index"] == 0
    decided = completion["choices"][0]["content_filter_results"]
    assert decided["hate"] == {"filtered": False, "severity": "low"}
    assert {"hate", "self_harm", "sexual", "violence"} <= decided.keys()


def test_a_filtered_completion_ends_with_its_finish_reason(
    azure_client: AzureOpenAI, http: httpx.Client
) -> None:
    choice = azure_client.chat.completions.create(
        model=DEPLOYMENT, messages=ask(text="No", fault="content_filter")
    ).choices[0]
    assert choice.finish_reason == "content_filter"
    assert not choice.message.content
    entry = http.get("/stuntllm/requests").json()["requests"][0]
    assert entry["status"] == 200


def test_a_stream(azure_client: AzureOpenAI, http: httpx.Client) -> None:
    body = {
        "messages": ask(text="Hello there"),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    chunks = stream_body(
        http, f"/openai/deployments/{DEPLOYMENT}/chat/completions?api-version={API_VERSION}", body
    )
    with_choices = [chunk for chunk in chunks if chunk["choices"]]
    assert all("content_filter_results" in chunk["choices"][0] for chunk in with_choices)
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["prompt_tokens"] == 10
    assert chunks[-1]["prompt_filter_results"][0]["prompt_index"] == 0
    stream = azure_client.chat.completions.create(
        model=DEPLOYMENT, messages=ask(text="Hello there"), stream=True
    )
    assert (
        "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
        == "Hello there"
    )


def test_embeddings(azure_client: AzureOpenAI) -> None:
    listed = azure_client.embeddings.create(
        model="text-embedding", input=[f"a string {marker(input=21)}"]
    )
    assert listed.model == "text-embedding"
    assert len(listed.data[0].embedding) == 1536
    assert listed.usage is not None
    assert listed.usage.prompt_tokens == 21


def test_responses(azure_client: AzureOpenAI) -> None:
    """With an endpoint and no deployment, the SDK asks `/openai/responses`."""
    result = azure_client.responses.create(
        model=DEPLOYMENT, input=f"hello {marker(text='Hi', input=3, output=4)}"
    )
    assert result.status == "completed"
    assert result.output[0].type == "message"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (3, 4)


def test_responses_on_a_deployment_path(http: httpx.Client) -> None:
    body = {"model": DEPLOYMENT, "input": f"hello {marker(text='Hi')}"}
    path = f"/openai/deployments/{DEPLOYMENT}/responses?api-version=2025-04-01-preview"
    response = http.post(path, json=body)
    assert response.status_code == 200
    assert response.json()["output"][0]["content"][0]["text"] == "Hi"
    assert response.headers["apim-request-id"] == response.headers["x-request-id"]


def test_images(azure_client: AzureOpenAI) -> None:
    result = azure_client.images.generate(
        model="gpt-image-1", prompt=f"a shy robot {marker(input=169, output=1056)}"
    )
    assert base64.b64decode(result.data[0].b64_json or "").startswith(b"\x89PNG")
    assert result.usage is not None
    assert result.usage.input_tokens == 169


def test_an_image_edit_on_a_deployment_path(server_url: str, http: httpx.Client) -> None:
    """The SDK finds the deployment path of a form only through `azure_deployment`."""
    client = azure(server_url, azure_deployment="gpt-image-1")
    uploaded = io.BytesIO(samples.image().data)
    uploaded.name = "robot.png"  # type: ignore[attr-defined]
    try:
        result = client.images.edit(
            model="gpt-image-1", image=uploaded, prompt=f"a shy robot {marker(tag='edit')}"
        )
    finally:
        client.close()
    assert result.data[0].b64_json
    entry = http.get("/stuntllm/requests", params={"tag": "edit"}).json()["requests"][0]
    assert entry["path"] == "/openai/deployments/gpt-image-1/images/edits"


def test_speech(azure_client: AzureOpenAI) -> None:
    sound = azure_client.audio.speech.create(
        model="tts", voice="alloy", input=f"Hello {marker()}", response_format="wav"
    )
    assert sound.content.startswith(b"RIFF")


def test_a_transcription_on_a_deployment_path(server_url: str) -> None:
    client = azure(server_url, azure_deployment="whisper")
    uploaded = io.BytesIO(samples.audio("wav").data)
    uploaded.name = "clip.wav"  # type: ignore[attr-defined]
    try:
        result = client.audio.transcriptions.create(
            model="whisper", file=uploaded, prompt=f"hi {marker(text='Hello there.')}"
        )
    finally:
        client.close()
    assert result.text == "Hello there."


def test_the_v1_path_takes_the_model_in_the_body(server_url: str) -> None:
    client = AzureOpenAI(
        base_url=f"{server_url}/openai/v1",
        api_key=TEST_KEY,
        api_version="preview",
        max_retries=0,
        timeout=15.0,
    )
    try:
        completion = client.chat.completions.create(model=DEPLOYMENT, messages=ask(tag="v1"))
    finally:
        client.close()
    assert completion.model == DEPLOYMENT


def test_the_v1_path_serves_every_operation(http: httpx.Client) -> None:
    for tail, body in (
        ("responses", {"model": "m", "input": "hi"}),
        ("embeddings", {"model": "m", "input": "hi"}),
        ("audio/speech", {"model": "m", "input": "hi", "voice": "alloy"}),
    ):
        response = http.post(f"/openai/v1/{tail}?api-version=preview", json=body)
        assert response.status_code == 200, tail


def test_a_request_without_an_api_version_is_refused(http: httpx.Client) -> None:
    response = http.post(
        f"/openai/deployments/{DEPLOYMENT}/chat/completions", json={"messages": ask()}
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "MissingApiVersionParameter"
    assert "api-version" in error["message"]
    assert response.headers["x-ms-error-code"] == "MissingApiVersionParameter"


def test_a_rate_limit(azure_client: AzureOpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        azure_client.chat.completions.create(
            model=DEPLOYMENT, messages=ask(fault="429", retry_after=0)
        )
    assert caught.value.status_code == 429
    assert caught.value.code == "429"


def test_an_unauthorized_request(azure_client: AzureOpenAI) -> None:
    with pytest.raises(openai.AuthenticationError) as caught:
        azure_client.chat.completions.create(model=DEPLOYMENT, messages=ask(fault="unauthorized"))
    assert caught.value.status_code == 401


def test_a_server_error_and_an_overload(azure_client: AzureOpenAI) -> None:
    with pytest.raises(openai.InternalServerError) as caught:
        azure_client.chat.completions.create(model=DEPLOYMENT, messages=ask(fault="500"))
    assert caught.value.status_code == 500
    with pytest.raises(openai.APIStatusError) as caught:
        azure_client.chat.completions.create(model=DEPLOYMENT, messages=ask(fault="529"))
    assert caught.value.status_code == 503


def test_reset_is_a_connection_error(azure_client: AzureOpenAI) -> None:
    with pytest.raises(openai.APIConnectionError):
        azure_client.chat.completions.create(model=DEPLOYMENT, messages=ask(fault="reset"))


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = azure(f"{server_url}/gw/dep-a")
    try:
        client.chat.completions.create(model=DEPLOYMENT, messages=ask(tag="labelled"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["path"]) == (
        "gw/dep-a",
        "azure_openai",
        f"/gw/dep-a/openai/deployments/{DEPLOYMENT}/chat/completions",
    )


def test_a_responses_body_the_api_refuses_is_refused(azure_client: AzureOpenAI) -> None:
    with pytest.raises(openai.BadRequestError, match=r"Unknown parameter: 'bogus'\."):
        azure_client.responses.create(model="gpt-4o", input="hi", extra_body={"bogus": 1})
