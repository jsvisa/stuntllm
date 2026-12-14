"""The token endpoint: any grant, a static bearer token, and no credential in the log.

The client is google-auth itself, the library every Google client library refreshes a
credential with: its refresh reaches the mock as it would reach Google, with nothing replaced
inside the process.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

from stuntllm.core.recorder import REDACTED
from stuntllm.protocols.google_auth.codec import ACCESS_TOKEN, EXPIRES_IN, OAuthTokenCodec
from stuntllm.testing import Running, running

FORM = (
    b"grant_type=refresh_token&refresh_token=stuntllm-refresh-token"
    b"&client_id=ci&client_secret=stuntllm-secret"
)
FORM_HEADERS = {"content-type": "application/x-www-form-urlencoded"}
JSON = {
    "grant_type": "refresh_token",
    "refresh_token": "stuntllm-refresh-token",
    "client_id": "stuntllm-tests.apps.googleusercontent.com",
    "client_secret": "stuntllm-secret",
}
"""A refresh as a form, and as google-auth sends one for an authorized-user credential."""

PROVIDERS = {
    "vertex": {"prefix": "vertex", "protocols": ["vertex_ai"], "models": {"gemini-test": {}}}
}
"""A provider that does not list the token endpoint: a credential's route is not gated."""


@pytest.fixture
def mock() -> Running:
    return running(providers=PROVIDERS)


def post(mock: Running, path: str, **options: Any) -> httpx.Response:
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        return client.post(path, **options)


def test_any_grant_is_answered_with_a_static_bearer_token(mock: Running) -> None:
    for options in (
        {"content": FORM, "headers": FORM_HEADERS},
        {"json": JSON},
        {"content": b""},
    ):
        answer = post(mock, "/token", **options)
        assert answer.status_code == 200
        assert answer.json() == {
            "access_token": ACCESS_TOKEN,
            "token_type": "Bearer",
            "expires_in": EXPIRES_IN,
        }
        assert answer.headers["cache-control"] == "no-store"
        assert answer.headers["content-type"] == "application/json; charset=utf-8"


def test_the_endpoint_is_reached_under_any_prefix_and_by_every_provider(mock: Running) -> None:
    """A deployment names it as its credential's `token_uri`, under whichever prefix."""
    for path in ("/token", "/vertex/token", "/vertex/team/token"):
        assert post(mock, path, json=JSON).status_code == 200
    assert [entry["provider"] for entry in mock.requests()] == [None, "vertex", "vertex"]
    assert {entry["protocol"] for entry in mock.requests()} == {"oauth_token"}
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        assert client.get("/token").status_code == 405


def test_a_directive_sets_the_token_and_how_long_it_is_good_for(mock: Running) -> None:
    own = post(mock, "/token", content=b"", headers={"x-stuntllm": 'text="tok-own"'})
    lasting = post(mock, "/token", content=b"", headers={"x-stuntllm": "output=7"})
    assert (own.json()["access_token"], own.json()["expires_in"]) == ("tok-own", EXPIRES_IN)
    assert (lasting.json()["access_token"], lasting.json()["expires_in"]) == (ACCESS_TOKEN, 7)


def test_a_fault_is_answered_in_google_s_oauth_error_shape(mock: Running) -> None:
    refused = post(mock, "/token", content=b"", headers={"x-stuntllm": "fault=unauthorized"})
    limited = post(mock, "/token", content=b"", headers={"x-stuntllm": "fault=429, retry_after=9"})
    assert refused.status_code == 401
    assert refused.json() == {"error": "invalid_client"}
    assert limited.status_code == 429
    assert (limited.json()["error"], limited.headers["retry-after"]) == (
        "rate_limit_exceeded",
        "9",
    )


def test_no_credential_reaches_the_log_in_a_body_any_more_than_in_a_header(mock: Running) -> None:
    post(
        mock,
        "/vertex/token",
        content=FORM,
        headers={**FORM_HEADERS, "Authorization": "Bearer stuntllm-authorization"},
    )
    post(mock, "/token", json=JSON)
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        text = client.get("/stuntllm/requests").text
    for secret in ("stuntllm-refresh-token", "stuntllm-secret", "stuntllm-authorization"):
        assert secret not in text
    form, as_json = mock.requests()
    # The body by its size and its type, the token it was answered with not at all.
    assert form["body"] == {"size": len(FORM), "content_type": "application/x-www-form-urlencoded"}
    assert form["body_bytes"] == len(FORM)
    assert as_json["body"]["content_type"] == "application/json"
    assert (form["answer"], as_json["answer"]) == (None, None)
    assert form["headers"]["authorization"] == REDACTED


def test_google_auth_refreshes_a_credential_against_the_mock(mock: Running) -> None:
    """The library's own refresh, with nothing replaced: the token it gets is the mock's."""
    credential = Credentials(
        token=None,
        refresh_token="stuntllm-refresh-token",
        token_uri=f"{mock.url}/vertex/token",
        client_id="stuntllm-tests.apps.googleusercontent.com",
        client_secret="stuntllm-secret",
    )
    credential.refresh(Request())
    assert credential.token == ACCESS_TOKEN
    assert credential.expiry is not None
    assert credential.valid


def test_the_codec_alone_is_a_codec_of_its_own() -> None:
    codec = OAuthTokenCodec()
    (route,) = codec.routes()
    assert (route.method, route.path, route.operation) == ("POST", "/token", "token")
    assert (codec.credential, codec.hides_body) == (True, True)
