"""Google's official SDK (google-genai) as the client of the video operations: an answer is right
only if it parses.

The SDK takes `generate_videos` only on Vertex AI, where it polls an operation by
`fetchPredictOperation`. Outside Vertex AI it refuses the call before sending anything, so the
Gemini API form is asked for by raw HTTP and read with the SDK's reader of an operation, the one
its own client would use.

`prompt` is deprecated in the SDK in favour of `source`; both send the same body, so the tests
use `source` and stay clear of the SDK's deprecation notice.
"""

import json
import re
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from google.genai import Client, errors, types

from stuntllm.protocols import sample_files

PROJECT, LOCATION, MODEL = "proj-1", "us-central1", "veo-3.1-generate-001"
RESOURCE = f"projects/{PROJECT}/locations/{LOCATION}/publishers/google/models/{MODEL}"

NO_TOKENS = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}

SAMPLE = sample_files.read("video.mp4")


def directive(**fields: Any) -> str:
    return json.dumps(fields)


@pytest.fixture
def genai(server_url: str) -> Iterator[Client]:
    """The SDK pointed at the mock, as a client of Vertex AI with an API key."""
    client = Client(
        vertexai=True,
        project=PROJECT,
        location=LOCATION,
        api_key="stuntllm-test-key",
        http_options={"base_url": server_url},
    )
    try:
        yield client
    finally:
        client.close()


def start(
    client: Client, prompt: str = "A cat walking", **config: Any
) -> types.GenerateVideosOperation:
    options = types.GenerateVideosConfig(**config) if config else None
    return client.models.generate_videos(
        model=MODEL, source=types.GenerateVideosSource(prompt=prompt), config=options
    )


def asked(
    client: Client, operation: types.GenerateVideosOperation, **directive_fields: Any
) -> types.GenerateVideosOperation:
    """Ask for an operation as the SDK does, with a directive in the headers when there is one."""
    config: Any = None
    if directive_fields:
        config = {"http_options": {"headers": {"x-stuntllm": directive(**directive_fields)}}}
    return client.operations.get(operation, config=config)


def identifier_of(operation: types.GenerateVideosOperation) -> str:
    return operation.name.rpartition("/")[2]


def logged(http: httpx.Client) -> list[dict[str, Any]]:
    return http.get("/stuntllm/requests").json()["requests"]


def test_an_operation_is_started_asked_for_and_its_video_is_read(genai: Client) -> None:
    operation = start(
        genai, duration_seconds=8, aspect_ratio="16:9", resolution="1080p", generate_audio=True
    )
    assert isinstance(operation, types.GenerateVideosOperation)
    assert operation.name.startswith(RESOURCE + "/operations/")
    assert re.fullmatch(r"\d{19}", identifier_of(operation)), operation.name
    assert (operation.done, operation.error, operation.response) == (False, None, None)
    assert operation.metadata["model"] == RESOURCE
    assert operation.metadata["genericMetadata"]["createTime"]
    # The loop the SDK documents: ask until the operation is done.
    asks = 0
    while not operation.done:
        operation = genai.operations.get(operation)
        asks += 1
    assert asks == 1
    video = operation.response.generated_videos[0].video
    assert video.video_bytes == SAMPLE
    assert (video.mime_type, video.uri) == (
        "video/mp4",
        f"gs://stuntllm/{identifier_of(operation)}.mp4",
    )
    assert (
        operation.result.rai_media_filtered_count,
        operation.result.rai_media_filtered_reasons,
    ) == (
        0,
        [],
    )


def test_the_polling_loop_runs_for_the_polls_a_marker_in_the_prompt_names(genai: Client) -> None:
    operation = start(genai, 'A cat walking [[stuntllm:{"job": "pending", "polls": 2}]]')
    seen = []
    while not operation.done:
        operation = genai.operations.get(operation)
        seen.append(operation.done)
    assert seen == [False, False, True]
    assert operation.response.generated_videos[0].video.video_bytes == SAMPLE


def test_a_directive_in_the_clients_headers_decides_what_a_request_finds(genai: Client) -> None:
    operation = start(genai)
    for _ in range(3):
        operation = asked(genai, operation, job="pending", polls=50)
        assert operation.done is False
    assert asked(genai, operation, job="complete").done is True


def test_a_failed_operation_says_why(genai: Client) -> None:
    operation = start(
        genai, 'A cat walking [[stuntllm:{"job": "fail", "job_error": "The prompt was refused."}]]'
    )
    assert operation.done is False
    failed = genai.operations.get(operation)
    assert failed.done is True
    assert failed.error == {
        "code": 3,
        "message": "The prompt was refused.",
        "status": "INVALID_ARGUMENT",
    }
    assert (failed.response, failed.result) == (None, None)


def test_an_operation_the_mock_never_started_is_not_found(genai: Client) -> None:
    unstarted = types.GenerateVideosOperation(name=RESOURCE + "/operations/0")
    with pytest.raises(errors.ClientError) as caught:
        genai.operations.get(unstarted)
    assert caught.value.code == 404
    assert RESOURCE in str(caught.value)


def test_the_request_that_finds_the_operation_done_is_logged_in_its_seconds(
    genai: Client, http: httpx.Client
) -> None:
    """An operation is metered in the seconds its request named, on the request whose answer
    first finds it done; the requests after it carry nothing. No credential is kept."""
    operation = start(genai, duration_seconds=8)
    assert logged(http)[-1]["usage"] is None
    assert genai.operations.get(operation).done is True
    assert logged(http)[-1]["usage"] == {**NO_TOKENS, "seconds": 8}
    assert genai.operations.get(operation).done is True
    assert logged(http)[-1]["usage"] is None
    assert {entry["headers"]["x-goog-api-key"] for entry in logged(http)} == {"<redacted>"}


def test_the_gemini_api_form_is_read_by_the_sdks_reader(server_url: str) -> None:
    """The Gemini API's own address: what its reader takes out of a done operation, and the
    download its `uri` names."""
    started = httpx.post(
        f"{server_url}/v1beta/models/{MODEL}:predictLongRunning",
        json={"instances": [{"prompt": "A cat walking"}], "parameters": {"durationSeconds": 4}},
    )
    operation = types.GenerateVideosOperation.from_api_response(started.json(), is_vertex_ai=False)
    assert operation.name == f"models/{MODEL}/operations/{identifier_of(operation)}"
    assert (operation.done, operation.response) == (False, None)
    assert operation.metadata["state"] == "PROCESSING"
    answered = httpx.get(f"{server_url}/v1beta/{operation.name}")
    done = types.GenerateVideosOperation.from_api_response(answered.json(), is_vertex_ai=False)
    assert done.done is True
    assert done.metadata["state"] == "SUCCEEDED"
    video = done.response.generated_videos[0].video
    assert (video.video_bytes, video.mime_type) == (SAMPLE, "video/mp4")
    download = httpx.get(f"{server_url}{video.uri}")
    assert (download.status_code, download.content) == (200, SAMPLE)
    assert download.headers["content-type"] == "video/mp4"
