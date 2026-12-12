"""Shared fixtures: the server running in-process, on a loopback socket, for every test.

No test may reach beyond this machine: `socket` refuses any connection or name lookup that is
not loopback, so a provider SDK pointed at the wrong address fails here instead of sending
something to a real provider.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from anthropic import Anthropic
from cohere import ClientV2
from openai import OpenAI

from stuntllm.server import Stuntllm
from stuntllm.testing import Running, running
from stuntllm.tests.echo import EchoCodec
from stuntllm.tests.proxy_harness import (
    BLOCKED_CONFIG,
    DEFAULT_CONFIG,
    ProxyFixture,
    filled,
    venv_litellm,
)

LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", b"127.0.0.1", b"::1", b"localhost"}


def block_outside_network() -> None:
    """Make `socket` refuse anything that is not loopback."""
    connect = socket.socket.connect

    def guarded_connect(sock: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address and address[0] not in LOOPBACK:
            raise RuntimeError(f"the tests do not reach {address[0]}: only loopback is allowed")
        connect(sock, address)

    getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host: Any, *args: Any, **options: Any) -> Any:
        if host not in LOOPBACK and host is not None:
            raise RuntimeError(f"the tests do not resolve {host!r}: only loopback is allowed")
        return getaddrinfo(host, *args, **options)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign, assignment]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]


block_outside_network()


# --- the server, with one codec made for tests of the server itself ---


@pytest.fixture(scope="session")
def echo() -> Iterator[Running]:
    """The server with one codec made for tests of the server itself. Its log is large
    enough for a whole session of tests."""
    mock = running([EchoCodec()], log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture(scope="session")
def echo_app(echo: Running) -> Stuntllm:
    """The application behind `echo`, for a test that calls it with no server in between."""
    return echo.app


@pytest.fixture
def base_url(echo: Running) -> Iterator[str]:
    """The server's URL, with an empty log and a full fault budget for the test."""
    echo.reset()
    yield echo.url
    echo.reset()


@pytest.fixture
def client(base_url: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=base_url, timeout=15) as client:
        yield client


# --- the server with every registered protocol ---


@pytest.fixture(scope="session")
def registry_server() -> Iterator[Running]:
    """The server with every registered protocol. Its log is large enough for a whole
    session of tests."""
    mock = running(log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def server_url(registry_server: Running) -> Iterator[str]:
    """The URL of the server that serves every registered protocol, its log emptied."""
    registry_server.reset()
    yield registry_server.url
    registry_server.reset()


@pytest.fixture
def http(server_url: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=server_url, timeout=15) as client:
        yield client


# --- the providers' official SDKs, pointed at the in-process server ---

TEST_KEY = "stuntllm-test-key"
"""A placeholder: the mock looks at no credential."""


@pytest.fixture
def anthropic_client(server_url: str) -> Iterator[Anthropic]:
    client = Anthropic(base_url=server_url, api_key=TEST_KEY, max_retries=0, timeout=15.0)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def openai_client(server_url: str) -> Iterator[OpenAI]:
    client = OpenAI(base_url=f"{server_url}/v1", api_key=TEST_KEY, max_retries=0, timeout=15.0)
    try:
        yield client
    finally:
        client.close()


def close_cohere(client: ClientV2) -> None:
    """Let a Cohere client go. The client has no close of its own: its HTTP client is the thing
    to close, and a test that makes a client of its own calls this once it is done with it, or
    the connection warns when the garbage collector finds it."""
    client._client_wrapper.httpx_client.httpx_client.close()  # type: ignore[attr-defined]


@pytest.fixture
def cohere_client(server_url: str) -> Iterator[ClientV2]:
    """Cohere's official client for its v2 API, pointed at the in-process server."""
    client = ClientV2(base_url=server_url, api_key=TEST_KEY, timeout=15)
    try:
        yield client
    finally:
        close_cohere(client)


# --- Google's official SDK (`google-genai`), pointed at the in-process server ---

GENAI_TIMEOUT_MS = 15_000
GENAI_PROJECT = "stuntllm-tests"
GENAI_LOCATION = "us-central1"


def gemini_sdk(base_url: str, api_version: str = "v1beta") -> Any:
    """The SDK pointed at the mock, for the Gemini API.

    An API key is passed on purpose. The SDK looks for one in the environment, and then for
    other credentials, only when it is given none, and these tests look for no credential.
    """
    from google import genai

    return genai.Client(
        api_key=TEST_KEY,
        http_options={
            "base_url": base_url,
            "api_version": api_version,
            "timeout": GENAI_TIMEOUT_MS,
        },
    )


def vertex_sdk(base_url: str, api_version: str = "v1") -> Any:
    """The SDK pointed at the mock, for Vertex AI in its express mode, which takes an API key.

    In express mode the SDK asks for nothing else. With a project and a location alone it would
    look for credentials on this machine before the first request.
    """
    from google import genai

    return genai.Client(
        vertexai=True,
        api_key=TEST_KEY,
        project=GENAI_PROJECT,
        location=GENAI_LOCATION,
        http_options={
            "base_url": base_url,
            "api_version": api_version,
            "timeout": GENAI_TIMEOUT_MS,
        },
    )


@pytest.fixture
def gemini_client(server_url: str) -> Iterator[Any]:
    """`google-genai` for the Gemini API, served by the in-process server."""
    client = gemini_sdk(server_url)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def vertex_client(server_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """`google-genai` for Vertex AI, served by the in-process server.

    For Vertex AI the SDK looks on the machine for a client certificate to present, unless the
    variable below says not to: a set value is honoured before any file is read.
    """
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
    client = vertex_sdk(server_url)
    try:
        yield client
    finally:
        client.close()


SIGV4_IN_FORM = (
    "AWS4-HMAC-SHA256 Credential=AKIASTUNTLLMTEST/20261210/us-east-1/bedrock/aws4_request, "
    "SignedHeaders=host;x-amz-date, Signature=" + "0" * 64
)
"""An `Authorization` header in SigV4's form. The mock checks the form and never the signature."""


@pytest.fixture
def signed() -> dict[str, str]:
    """Headers that make a plain HTTP request look signed to Bedrock."""
    return {"Authorization": SIGV4_IN_FORM}


def boto(service: str, server_url: str) -> Any:
    """boto3's client for one AWS service, pointed at the in-process server with placeholder
    keys."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        service,
        endpoint_url=server_url,
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        config=Config(retries={"max_attempts": 0}, connect_timeout=5, read_timeout=20),
    )


@pytest.fixture
def bedrock(server_url: str) -> Iterator[Any]:
    """boto3's Bedrock Runtime client, pointed at the in-process server with placeholder keys."""
    client = boto("bedrock-runtime", server_url)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def bedrock_control(server_url: str) -> Iterator[Any]:
    """boto3's Bedrock client, the service that runs model invocation jobs."""
    client = boto("bedrock", server_url)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def bedrock_agent(server_url: str) -> Iterator[Any]:
    """boto3's Agents for Bedrock Runtime client, where Rerank lives, pointed at the mock."""
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-agent-runtime",
        endpoint_url=server_url,
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        config=Config(retries={"max_attempts": 0}, connect_timeout=5, read_timeout=20),
    )
    try:
        yield client
    finally:
        client.close()


# --- the LiteLLM proxy, a real process beside the server ---
#
# The compatibility suite drives `litellm.completion()` as a library. A proxy deployment
# runs more: the config parsing, the callback registry, the auth layer, the router, the
# `/v1` routes. These fixtures stand the real proxy process up beside the server; see
# `stuntllm.tests.proxy_harness`. Both processes share the registry server, reset per test.


def _proxy_process(
    mock: Running,
    config: dict[str, Any],
    *,
    tmp_path_factory: pytest.TempPathFactory,
    with_callback: bool = False,
) -> ProxyFixture:
    """The ready proxy of the `litellm` version installed here, its deployments on `mock`.

    No `litellm` installed means these tests skip, like the rest of the LiteLLM suite. The
    `litellm[proxy]` venv of the version installed here is built once beside the checkout.
    """
    pytest.importorskip("litellm")
    import importlib.metadata

    version = importlib.metadata.version("litellm")
    root = Path(__file__).resolve().parents[2]
    from stuntllm.tests.proxy_harness import ProxyProcess

    process = ProxyProcess.start(
        venv_litellm(version, root),
        filled(config, mock.url),
        workdir=tmp_path_factory.mktemp("proxy"),
        with_callback=with_callback,
    )
    return ProxyFixture(process, mock)


@pytest.fixture(scope="session")
def proxy_process(
    registry_server: Running, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[ProxyFixture]:
    """The proxy on the default config: one deployment per protocol, both on the server."""
    fixture = _proxy_process(registry_server, DEFAULT_CONFIG, tmp_path_factory=tmp_path_factory)
    try:
        yield fixture
    finally:
        fixture.process.close()


@pytest.fixture
def proxy(proxy_process: ProxyFixture) -> Iterator[ProxyFixture]:
    """The default proxy, the server's log emptied for the test."""
    proxy_process.mock.reset()
    yield proxy_process
    proxy_process.mock.reset()


@pytest.fixture(scope="session")
def proxy_cases_process(
    registry_server: Running, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[ProxyFixture]:
    """A second proxy whose config adds the special cases: a group whose only deployment is
    blocked, and a custom callback. It shares the server with `proxy`, reset per test."""
    fixture = _proxy_process(
        registry_server, BLOCKED_CONFIG, tmp_path_factory=tmp_path_factory, with_callback=True
    )
    try:
        yield fixture
    finally:
        fixture.process.close()


@pytest.fixture
def proxy_cases(proxy_cases_process: ProxyFixture) -> Iterator[ProxyFixture]:
    """The cases proxy, the server's log emptied for the test."""
    proxy_cases_process.mock.reset()
    yield proxy_cases_process
    proxy_cases_process.mock.reset()
