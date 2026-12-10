"""Shared fixtures: the server running in-process, on a loopback socket, for every test."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator

import httpx
import pytest
import uvicorn

from stuntllm.server import Stuntllm, build_app
from stuntllm.tests.echo import EchoCodec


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


@pytest.fixture(scope="session")
def echo_app() -> Stuntllm:
    """The server with one codec made for tests, so the server's own behaviour can be seen."""
    from stuntllm.core.recorder import Recorder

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
