"""Google's official SDK (google-genai) as the client of the video operations: an answer is right
only if it parses.

The SDK takes `generate_videos` only on Vertex AI, where it polls an operation by
`fetchPredictOperation`. Outside Vertex AI it refuses the call before sending anything, so the
Gemini API form is asked for by raw HTTP and read with the SDK's reader of an operation, the one
its own client would use.

Vertex AI is reached on two paths. With a project and a location the path names both; with an
API key and neither, the SDK sends `publishers/google/models/{model}` alone.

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

from stuntllm.transports import samples

PROJECT, LOCATION, MODEL = "proj-1", "us-central1", "veo-3.1-generate-001"
RESOURCE = f"projects/{PROJECT}/locations/{LOCATION}/publishers/google/models/{MODEL}"
BARE_RESOURCE = f"publishers/google/models/{MODEL}"
"""The same model on the path of a client that names no project or location."""

NO_TOKENS = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}

SAMPLE = samples.video().data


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


@pytest.fixture
def bare_genai(server_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    """The SDK pointed at the mock, as a client of Vertex AI with an API key and no project or
    location.

    The variable keeps the SDK from looking on this machine for a client certificate, as the
    shared `vertex_client` fixture does.
    """
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
    client = Client(
        vertexai=True, api_key="stuntllm-test-key", http_options={"base_url": server_url}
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


def test_vertex_ai_with_no_project_in_the_path_is_served_end_to_end(
    bare_genai: Client, http: httpx.Client
) -> None:
    """A client of Vertex AI with an API key and no project or location names its model as
    `publishers/google/models/{model}`. The SDK starts an operation on that path, asks for it
    there until it is done and reads the video; the request that finds it done is logged in its
    seconds, and no credential is."""
    operation = start(
        bare_genai,
        'A cat walking [[stuntllm:{"job": "pending", "polls": 2}]]',
        duration_seconds=8,
    )
    assert operation.name.startswith(BARE_RESOURCE + "/operations/")
    assert re.fullmatch(r"\d{19}", identifier_of(operation)), operation.name
    assert (operation.done, operation.metadata["model"]) == (False, BARE_RESOURCE)
    # The loop the SDK documents: ask until the operation is done.
    seen = []
    while not operation.done:
        operation = bare_genai.operations.get(operation)
        seen.append(operation.done)
    assert seen == [False, False, True]
    video = operation.response.generated_videos[0].video
    assert (video.video_bytes, video.mime_type) == (SAMPLE, "video/mp4")
    entries = logged(http)
    # What went over the wire: four requests, each on the path with no project, naming the
    # model by what the path gives. The seconds are on the third ask, the request that found it
    # done.
    model = f"/v1beta1/{BARE_RESOURCE}"
    assert [entry["path"].removeprefix(model) for entry in entries] == [
        ":predictLongRunning",
        ":fetchPredictOperation",
        ":fetchPredictOperation",
        ":fetchPredictOperation",
    ]
    assert {entry["protocol"] for entry in entries} == {"gemini_video"}
    assert [entry["model"] for entry in entries] == [MODEL, "", "", ""]
    assert [entry["usage"] for entry in entries] == [
        None,
        None,
        None,
        {**NO_TOKENS, "seconds": 8},
    ]
    assert {entry["headers"]["x-goog-api-key"] for entry in entries} == {"<redacted>"}
    # An operation no request started is not found on that path either.
    unstarted = types.GenerateVideosOperation(name=BARE_RESOURCE + "/operations/0")
    with pytest.raises(errors.ClientError) as caught:
        bare_genai.operations.get(unstarted)
    assert (caught.value.code, BARE_RESOURCE in str(caught.value)) == (404, True)


def test_the_operation_of_a_path_with_no_project_is_found_by_a_get_of_its_name(
    server_url: str,
) -> None:
    """The SDK asks by `fetchPredictOperation`. A GET of the operation's name, on the same path,
    finds it too, and the SDK's reader of Vertex AI takes the answer."""
    started = httpx.post(
        f"{server_url}/v1beta1/{BARE_RESOURCE}:predictLongRunning",
        json={"instances": [{"prompt": "A cat walking"}], "parameters": {"durationSeconds": 4}},
    )
    assert started.status_code == 200
    operation = types.GenerateVideosOperation.from_api_response(started.json(), is_vertex_ai=True)
    assert operation.name == f"{BARE_RESOURCE}/operations/{identifier_of(operation)}"
    assert (operation.done, operation.metadata["model"]) == (False, BARE_RESOURCE)
    answered = httpx.get(f"{server_url}/v1beta1/{operation.name}")
    done = types.GenerateVideosOperation.from_api_response(answered.json(), is_vertex_ai=True)
    assert (answered.status_code, done.done, done.name) == (200, True, operation.name)
    assert done.response.generated_videos[0].video.video_bytes == SAMPLE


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
