"""Routing to a declared provider: by the label's prefix, its protocols and its models.

The mock runs with providers declared, and each provider's official SDK is the client: a
refusal counts as right only when the SDK raises the exception it raises for the vendor's.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import anthropic
import botocore.exceptions
import httpx
import openai
import pytest
import websockets.exceptions
from websockets.sync.client import connect

from stuntllm.conftest import boto
from stuntllm.testing import Running, running

ARN = "arn:aws:bedrock:us-east-1:000000000000:inference-profile/us.anthropic.claude-test-v1:0"
"""A model id with slashes of its own: the SDK sends it percent-encoded, as one segment."""

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "models": {"claude-test": {"aliases": ["claude-alias"]}},
    },
    "openai": {
        "prefix": "oa",
        "protocols": ["openai_chat", "openai_responses", "openai_embeddings"],
        "models": {"gpt-test": {"protocols": ["openai_chat"]}},
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_converse", "bedrock_invoke"],
        "models": {"anthropic.claude-test-v1:0": {}, ARN: {}},
    },
    "google": {
        "prefix": "google",
        "protocols": ["gemini", "vertex_ai"],
        "models": {"gemini-test": {}},
    },
    "azure": {"prefix": "azure", "protocols": ["azure_openai"], "models": {"dep-test": {}}},
    "deepseek": {
        "prefix": "ds",
        "protocols": ["openai_compatible"],
        "models": {"deepseek-test": {}},
    },
}
PREFIXES = "anthropic, azure, bedrock, ds, google and oa"
UNPREFIXED = f"No provider is declared for the prefix ''. The declared prefixes are {PREFIXES}."


@pytest.fixture(scope="session")
def standing() -> Iterator[Running]:
    """The mock standing in for every provider above, its log large enough for a session."""
    mock = running(providers=PROVIDERS, log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def url(standing: Running) -> Iterator[str]:
    """Its URL, the log emptied for the test."""
    standing.reset()
    yield standing.url
    standing.reset()


def ask(content: str = "hello") -> list[dict[str, Any]]:
    return [{"role": "user", "content": content}]


def logged(url: str) -> list[dict[str, Any]]:
    """The mock's request log, read over HTTP once the test's requests are done."""
    with httpx.Client(base_url=url, timeout=15) as client:
        return client.get("/stuntllm/requests").json()["requests"]


def post(url: str, path: str, body: object) -> httpx.Response:
    with httpx.Client(base_url=url, timeout=15) as client:
        return client.post(path, json=body)


def test_without_a_declared_prefix_a_request_is_a_404_naming_the_prefixes(url: str) -> None:
    response = post(url, "/v1/messages", {"model": "claude-test", "messages": ask()})
    assert response.status_code == 404
    assert response.json() == {
        "type": "error",
        "error": {"type": "not_found_error", "message": UNPREFIXED},
    }


def test_a_route_nobody_serves_under_no_declared_prefix_says_both(url: str) -> None:
    nowhere = post(url, "/nowhere/v1/nope", {})
    under = post(url, "/anthropic/v1/nope", {})
    problem = nowhere.json()["error"]
    assert problem["message"] == (
        f"No route for POST /nowhere/v1/nope. The declared provider prefixes are {PREFIXES}."
    )
    assert problem["routes"]
    # An unknown route says what prefixes there are, whoever it was meant for.
    assert under.json()["error"]["message"] == (
        f"No route for POST /anthropic/v1/nope. The declared provider prefixes are {PREFIXES}."
    )
    assert [entry["provider"] for entry in logged(url)] == [None, None]


def test_a_protocol_the_provider_does_not_serve_is_a_404_in_the_requests_own_format(
    url: str,
) -> None:
    """The request is written in OpenAI's protocol, so OpenAI's is the format it is refused
    in, and the OpenAI SDK raises its own 404."""
    with (
        openai.OpenAI(base_url=f"{url}/anthropic/v1", api_key="x", max_retries=0) as gpt,
        pytest.raises(openai.NotFoundError, match="does not serve openai_chat"),
    ):
        gpt.chat.completions.create(model="gpt-test", messages=ask())
    response = post(url, "/anthropic/v1/chat/completions", {"model": "gpt-test", "messages": ask()})
    assert response.status_code == 404
    assert response.json()["error"] == {
        "message": "anthropic does not serve openai_chat. It serves anthropic_messages.",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }
    entry = logged(url)[0]
    assert (entry["label"], entry["provider"], entry["status"]) == (
        "anthropic",
        "anthropic",
        404,
    )


def test_the_provider_is_reached_through_a_longer_label_and_named_in_the_log(url: str) -> None:
    claude = anthropic.Anthropic(base_url=f"{url}/anthropic", api_key="x", max_retries=0)
    try:
        # A label may say more than the prefix: a deployment of the provider's own.
        message = claude.messages.create(
            model="claude-alias",
            max_tokens=64,
            messages=ask('hi [[stuntllm:{"text": "own"}]]'),
        )
    finally:
        claude.close()
    refused = post(
        url,
        "/anthropic/dep-1/v1/messages",
        {"model": "claude-nope", "max_tokens": 16, "messages": ask()},
    )
    entries = [entry for entry in logged(url) if entry["path"].endswith("/v1/messages")]
    assert [(entry["label"], entry["provider"], entry["status"]) for entry in entries] == [
        ("anthropic", "anthropic", 200),
        ("anthropic/dep-1", "anthropic", 404),
    ]
    # A directive still scripts the answer, under a declared provider.
    assert (message.content[0].text, entries[0]["directive"]["text"]) == ("own", "own")
    assert refused.json()["error"] == {"type": "not_found_error", "message": "model: claude-nope"}


def test_an_unknown_model_is_the_protocols_own_model_not_found(url: str) -> None:
    anthropic_answer = post(
        url,
        "/anthropic/v1/messages",
        {"model": "claude-nope", "max_tokens": 16, "messages": ask()},
    )
    chat = post(url, "/oa/v1/chat/completions", {"model": "gpt-nope", "messages": ask()})
    responses = post(url, "/oa/v1/responses", {"model": "gpt-nope", "input": "hi"})
    deepseek = post(
        url, "/ds/deepseek/chat/completions", {"model": "deepseek-nope", "messages": ask()}
    )
    gemini = post(
        url,
        "/google/v1beta/models/gemini-nope:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    )
    vertex = post(
        url,
        "/google/v1/projects/p/locations/us-central1/publishers/google/models/nope:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    )
    azure = post(
        url,
        "/azure/openai/deployments/dep-nope/chat/completions?api-version=2024-10-21",
        {"messages": ask()},
    )
    assert anthropic_answer.status_code == 404
    assert anthropic_answer.json() == {
        "type": "error",
        "error": {"type": "not_found_error", "message": "model: claude-nope"},
    }
    missing = "The model `gpt-nope` does not exist or you do not have access to it."
    assert chat.status_code == 404
    assert chat.json()["error"] == {
        "message": missing,
        "type": "invalid_request_error",
        "param": None,
        "code": "model_not_found",
    }
    assert responses.status_code == 404
    assert responses.json()["error"] == {
        "code": "model_not_found",
        "message": missing,
        "param": None,
        "type": "invalid_request_error",
    }
    # DeepSeek answers a 400 of its own, not OpenAI's 404.
    assert deepseek.status_code == 400
    assert deepseek.json()["error"] == {
        "message": "Model Not Exist",
        "type": "invalid_request_error",
        "param": None,
        "code": "invalid_request_error",
    }
    assert gemini.status_code == vertex.status_code == 404
    assert gemini.json()["error"] == {
        "code": 404,
        "message": (
            "models/gemini-nope is not found for API version v1beta, or is not supported for "
            "generateContent. Call ListModels to see the list of available models and their "
            "supported methods."
        ),
        "status": "NOT_FOUND",
    }
    assert vertex.json()["error"] == {
        "code": 404,
        "message": (
            "Publisher Model `projects/p/locations/us-central1/publishers/google/models/nope` "
            "was not found or your project does not have access to it."
        ),
        "status": "NOT_FOUND",
    }
    assert azure.status_code == 404
    assert azure.headers["x-ms-error-code"] == "DeploymentNotFound"
    assert azure.json()["error"] == {
        "code": "DeploymentNotFound",
        "message": (
            "The API deployment for this resource does not exist. If you created the deployment "
            "within the last 5 minutes, please wait a moment and try again."
        ),
        "param": None,
        "type": None,
    }
    entries = logged(url)
    # Each entry names the provider that refused it, and the model that was asked for.
    assert [entry["provider"] for entry in entries] == [
        "anthropic",
        "openai",
        "openai",
        "deepseek",
        "google",
        "google",
        "azure",
    ]
    assert [entry["model"] for entry in entries] == [
        "claude-nope",
        "gpt-nope",
        "gpt-nope",
        "deepseek-nope",
        "gemini-nope",
        "nope",
        "dep-nope",
    ]


def test_the_sdks_raise_their_not_found(url: str) -> None:
    claude = anthropic.Anthropic(base_url=f"{url}/anthropic", api_key="x", max_retries=0)
    gpt = openai.OpenAI(base_url=f"{url}/oa/v1", api_key="x", max_retries=0)
    try:
        with pytest.raises(anthropic.NotFoundError, match="model: claude-nope") as missing:
            claude.messages.create(model="claude-nope", max_tokens=16, messages=ask())
        assert missing.value.status_code == 404
        with pytest.raises(openai.NotFoundError, match="does not exist"):
            gpt.chat.completions.create(model="gpt-nope", messages=ask())
        with pytest.raises(openai.NotFoundError, match="does not exist"):
            gpt.responses.create(model="gpt-nope", input="hi")
    finally:
        claude.close()
        gpt.close()


def test_a_model_is_served_only_on_the_protocols_its_table_names(url: str) -> None:
    refused = post(url, "/oa/v1/responses", {"model": "gpt-test", "input": "hi"})
    answered = post(url, "/oa/v1/chat/completions", {"model": "gpt-test", "messages": ask()})
    assert refused.status_code == 404
    assert refused.json()["error"]["message"] == (
        "openai serves gpt-test on openai_chat only, not on openai_responses."
    )
    assert answered.status_code == 200
    assert answered.json()["model"] == "gpt-test"


def test_bedrock_refuses_a_model_it_does_not_know_with_a_validation_exception(url: str) -> None:
    bedrock = boto("bedrock-runtime", f"{url}/bedrock")
    body = json.dumps(
        {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 16, "messages": ask()}
    ).encode()
    try:
        calls = [
            lambda: bedrock.converse(
                modelId="never-listed", messages=[{"role": "user", "content": [{"text": "hi"}]}]
            ),
            lambda: bedrock.invoke_model(modelId="never-listed", body=body),
        ]
        for call in calls:
            with pytest.raises(botocore.exceptions.ClientError) as caught:
                call()
            assert caught.value.response["Error"] == {
                "Code": "ValidationException",
                "Message": "The provided model identifier is invalid.",
            }
            assert caught.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400
        # A model id that is an ARN reaches the mock whole: the SDK sends its slashes
        # percent-encoded, and they are one segment's.
        response = bedrock.converse(
            modelId=ARN,
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
            inferenceConfig={"maxTokens": 16},
        )
    finally:
        bedrock.close()
    # Answered, with the text and the usage a request with no directive gets.
    (text,) = [block["text"] for block in response["output"]["message"]["content"]]
    assert text
    assert (response["usage"]["outputTokens"], response["stopReason"]) == (16, "max_tokens")
    (entry,) = [entry for entry in logged(url) if "inference-profile" in entry["path"]]
    assert (entry["model"], entry["label"], entry["provider"]) == (ARN, "bedrock", "bedrock")


def test_an_operation_the_provider_does_not_serve_is_refused_before_its_body_is_read(
    url: str,
) -> None:
    response = post(url, "/bedrock/model-invocation-job", {"nonsense": True})
    assert response.status_code == 404
    assert response.headers["x-amzn-errortype"] == "ResourceNotFoundException"
    assert response.json() == {
        "message": (
            "bedrock does not serve bedrock_batch. It serves bedrock_converse and bedrock_invoke."
        )
    }


def test_a_provider_may_answer_any_model() -> None:
    providers = {
        "lenient": {
            "prefix": "lenient",
            "protocols": ["anthropic_messages"],
            "unknown_models": "answer",
        }
    }
    with running(providers=providers) as mock:
        claude = anthropic.Anthropic(base_url=mock.url + "/lenient", api_key="x", max_retries=0)
        try:
            message = claude.messages.create(
                model="whatever-anyone-sends", max_tokens=16, messages=ask()
            )
        finally:
            claude.close()
        (entry,) = mock.requests()
    assert message.content[0].text  # type: ignore[union-attr]
    assert (message.usage.output_tokens, message.stop_reason) == (16, "max_tokens")
    assert (entry["model"], entry["provider"]) == ("whatever-anyone-sends", "lenient")


def test_a_socket_route_the_provider_does_not_serve_is_refused(url: str) -> None:
    socket_url = f"{url.replace('http://', 'ws://')}/anthropic/v1/realtime?model=x"
    with pytest.raises(websockets.exceptions.WebSocketException), connect(socket_url, proxy=None):
        pass


def test_with_no_provider_declared_the_log_names_none() -> None:
    with running() as mock:
        post(mock.url, "/v1/chat/completions", {"model": "any-model", "messages": ask()})
    (entry,) = mock.requests()
    assert "provider" not in entry
