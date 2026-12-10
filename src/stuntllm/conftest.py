"""Shared fixtures: the server running in-process, on a loopback socket, for every test.

No test may reach beyond this machine: `socket` refuses any connection or name lookup that is
not loopback, so a provider SDK pointed at the wrong address fails here instead of sending
something to a real provider.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
import uvicorn
from anthropic import Anthropic
from cohere import ClientV2
from openai import OpenAI

from stuntllm.core.recorder import Recorder
from stuntllm.server import Stuntllm, build_app
from stuntllm.tests.echo import EchoCodec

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


class Running:
    """A server on its own thread of this process, with the port it listens on."""

    def __init__(self, app: Stuntllm) -> None:
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=0,
            log_level="warning",
            access_log=False,
            lifespan="off",
            timeout_graceful_shutdown=1,
        )
        listener = config.bind_socket()
        self.port: int = listener.getsockname()[1]
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        self.thread.start()
        _wait_for(lambda: self.server.started, "the server did not start")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)
        assert not self.thread.is_alive(), "the server did not stop"


def _wait_for(condition: Callable[[], bool], message: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise RuntimeError(message)
        time.sleep(0.005)


# --- the server, with one codec made for tests of the server itself ---


@pytest.fixture(scope="session")
def echo_app() -> Stuntllm:
    return build_app([EchoCodec()], recorder=Recorder(capacity=10_000), access_log=False)


@pytest.fixture(scope="session")
def echo(echo_app: Stuntllm) -> Iterator[Running]:
    running = Running(echo_app)
    try:
        yield running
    finally:
        running.stop()


@pytest.fixture
def base_url(echo: Running, echo_app: Stuntllm) -> Iterator[str]:
    """The server's URL, with an empty log and a full fault budget for the test."""
    echo_app.reset()
    yield echo.base_url
    echo_app.reset()


@pytest.fixture
def client(base_url: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=base_url, timeout=15) as client:
        yield client


# --- the server with every registered protocol ---


@pytest.fixture(scope="session")
def registry_app() -> Stuntllm:
    return build_app(recorder=Recorder(capacity=10_000), access_log=False)


@pytest.fixture(scope="session")
def registry_server(registry_app: Stuntllm) -> Iterator[Running]:
    running = Running(registry_app)
    try:
        yield running
    finally:
        running.stop()


@pytest.fixture
def server_url(registry_server: Running, registry_app: Stuntllm) -> Iterator[str]:
    """The URL of the server that serves every registered protocol, its log emptied."""
    registry_app.reset()
    yield registry_server.base_url
    registry_app.reset()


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
