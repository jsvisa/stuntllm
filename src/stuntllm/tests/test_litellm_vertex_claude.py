"""LiteLLM's Vertex AI adapter, reaching Claude on Vertex AI through the mock.

Pinned on LiteLLM 1.113.2, with google-auth 2.63.4. Two things are driven here that the other
Vertex pins stand in for.

The adapter authenticates with a Google token, refreshed by google-auth before it sends
anything. A deployed gateway cannot have that refresh replaced inside its process, so the mock
serves the token endpoint itself and the credential's `token_uri` points at it: nothing is
patched, and a version that refreshes elsewhere lands on the mock or fails here.

The credential is a service account's JSON, which is the one kind whose `token_uri` reaches the
refresh: google-auth reads it from the JSON for a service account (`from_service_account_info`)
and for an authorized user overrides it with Google's own endpoint (`from_authorized_user_info`,
"always overrides"). So the adapter's refresh is a JWT-bearer grant signed with the account's
key, and the mock, which looks at no credential, answers it like any other. The key is made for
the test and thrown away with it.

And LiteLLM sends Claude to `publishers/anthropic/models/{model}:rawPredict` with Anthropic's
Messages body, where it sends Gemini to `generateContent`. The mock serves both.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from stuntllm.testing import Running, running
from stuntllm.tests.litellm_compat import chat, configure, litellm

configure()

MODEL = "claude-sonnet-4-5@default"
"""A model of Vertex AI as its clients write it: the path's id, the alias name after `@`."""

PROVIDERS = {
    "vertex": {
        "prefix": "vertex",
        "protocols": ["vertex_ai"],
        "models": {MODEL: {"rules": ["anthropic-thinking-budget"]}},
    }
}
RAW_PREDICT = (
    "/vertex/v1/projects/stuntllm-tests/locations/us-central1/publishers/anthropic/models/"
    f"{MODEL}:rawPredict"
)
CLIENT_EMAIL = "stuntllm-tests@stuntllm-tests.iam.gserviceaccount.com"


def service_account(token_uri: str) -> dict[str, str]:
    """A service account's JSON, as the cloud console hands one over, with a key made here."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_key = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return {
        "type": "service_account",
        "project_id": "stuntllm-tests",
        "private_key_id": "stuntllm-tests-key",
        "private_key": private_key,
        "client_email": CLIENT_EMAIL,
        "client_id": "stuntllm-tests",
        "token_uri": token_uri,
    }


def deployment(url: str, model: str = MODEL) -> dict[str, Any]:
    """A deployment on the mock, and its credential names the mock's token endpoint, as a real
    one names Google's.

    `api_base` is the model's own URL, the provider's prefix in front of it: LiteLLM grafts
    Vertex's path onto an `api_base` only when its path is empty or a bare API version, and
    otherwise appends the method to it (`{api_base}:rawPredict`, and `?alt=sse` to stream;
    LiteLLM 1.113.2, `_check_custom_proxy`). A prefix is neither, so it carries the path.
    """
    location = "us-central1"
    model_url = f"{url}/vertex/v1/projects/stuntllm-tests/locations/{location}/publishers/anthropic"
    return {
        "model": f"vertex_ai/{model}",
        "api_base": f"{model_url}/models/{model}",
        "vertex_project": "stuntllm-tests",
        "vertex_location": location,
        "vertex_credentials": service_account(f"{url}/vertex/token"),
    }


def hi() -> list[dict[str, Any]]:
    return [{"role": "user", "content": "hi"}]


@pytest.fixture(scope="session")
def vendors() -> Iterator[Running]:
    mock = running(providers=PROVIDERS, log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def url(vendors: Running) -> Iterator[str]:
    vendors.reset()
    yield vendors.url
    vendors.reset()


def test_the_adapter_refreshes_its_token_at_the_mock_and_then_reaches_claude(
    vendors: Running, url: str
) -> None:
    answer = chat(url, deployment(url), max_tokens=64, messages=hi())
    entries = vendors.requests()
    # First the refresh, on the credential's own `token_uri`; then Claude, with that token.
    assert [entry["protocol"] for entry in entries] == ["oauth_token", "vertex_ai"]
    refresh, request = entries
    assert (refresh["path"], refresh["status"]) == ("/vertex/token", 200)
    assert request["path"] == RAW_PREDICT
    assert (request["provider"], request["model"], request["status"]) == ("vertex", MODEL, 200)
    assert request["body"]["anthropic_version"] == "vertex-2023-10-16"
    assert "model" not in request["body"]
    # What the client got is Anthropic's answer, with the usage counted from the request.
    assert answer.choices[0].finish_reason == "length"
    assert answer.usage.completion_tokens == 64


def test_no_credential_reaches_the_log_on_either_request(vendors: Running, url: str) -> None:
    credential = deployment(url)["vertex_credentials"]
    assert isinstance(credential, dict)
    chat(url, deployment(url), max_tokens=64, messages=hi())
    refresh, request = vendors.requests()
    # The refresh's body carried a signed assertion: the log kept its size and type only, and
    # the token it was answered with not at all.
    assert refresh["body"]["content_type"] == "application/x-www-form-urlencoded"
    assert request["headers"]["authorization"] == "<redacted>"
    dumped = repr(vendors.requests())
    assert "PRIVATE KEY" not in dumped
    assert CLIENT_EMAIL not in dumped


def test_an_unknown_model_on_vertex_is_anthropics_not_found(vendors: Running, url: str) -> None:
    with pytest.raises(litellm.NotFoundError, match="model: claude-nope@default"):
        chat(url, deployment(url, "claude-nope@default"), max_tokens=64, messages=hi())
    request = [entry for entry in vendors.requests() if entry["protocol"] == "vertex_ai"][-1]
    assert (request["status"], request["provider"]) == (404, "vertex")


def test_a_stream_of_claude_on_vertex_is_anthropics_event_stream(
    vendors: Running, url: str
) -> None:
    chunks = list(chat(url, deployment(url), max_tokens=64, stream=True, messages=hi()))
    text = "".join(
        chunk.choices[0].delta.content or "" for chunk in chunks if getattr(chunk, "choices", None)
    )
    assert text
    reasons = [c.choices[0].finish_reason for c in chunks if getattr(c, "choices", None)]
    assert [reason for reason in reasons if reason] == ["length"]
    request = [entry for entry in vendors.requests() if entry["protocol"] == "vertex_ai"][-1]
    assert request["path"].endswith(f"{MODEL}:streamRawPredict")
    assert request["stream"] is True
