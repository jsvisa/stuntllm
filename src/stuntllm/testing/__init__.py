"""The mock inside a test process: no process to start and no port to pick.

`running()` starts the server on a free port of this machine's loopback, on a thread of this
process, and hands back the object that reaches it: its URL, its request log and its reset.
Every registered protocol is served on it, as the `stuntllm` command serves them.

    from openai import OpenAI
    from stuntllm.testing import running

    with running() as mock, OpenAI(base_url=mock.url + "/v1", api_key="stuntllm") as gpt:
        gpt.chat.completions.create(...)
        entry = mock.requests(tag="t1")[0]

Under pytest the fixture `stuntllm` is the same mock, one for each test. It is defined in
`pytest_plugin`, a module of its own: that one imports pytest, and this package never
imports it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any

import uvicorn

from stuntllm.config import ConfigError, check_document, with_preset
from stuntllm.core.recorder import BODY_LIMIT, CAPACITY, Recorder
from stuntllm.protocols.base import Codec
from stuntllm.server import Stuntllm, build_app
from stuntllm.vendors.models import ProviderError

HOST = "127.0.0.1"
"""Where a mock in a test process listens: this machine's loopback, and nowhere else."""

DEFAULT_LOG_LEVEL = "warning"
"""The server's own log level unless a test says otherwise, as it is for the command."""

START_TIMEOUT = 15.0
"""How long a mock is given to start listening before it is said not to have started."""

STOP_TIMEOUT = 10.0
"""How long `stop()` waits for the server's thread before it says the mock did not stop."""

SETTLE_TIMEOUT = 5.0
"""How long a read of the log waits for the answers already sent to be written to it."""


class Running:
    """A server on its own thread of this process, listening on a port of the loopback.

    `running()` makes one for the mock as a whole. Made directly, it serves an application
    the test built itself with `build_app`. It stops on leaving a `with` block, or on
    `stop()`, and then its thread has ended and its port is free again.
    """

    def __init__(self, app: Stuntllm, *, log_level: str = DEFAULT_LOG_LEVEL) -> None:
        self.app = app
        config = uvicorn.Config(
            app,
            host=HOST,
            port=0,
            log_level=log_level,
            access_log=False,
            lifespan="off",
            timeout_graceful_shutdown=1,
        )
        self._listener = listener = config.bind_socket()
        self.port: int = listener.getsockname()[1]
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(
            target=self.server.run,
            kwargs={"sockets": [listener]},
            name=f"stuntllm:{self.port}",
            daemon=True,
        )
        try:
            self.thread.start()
            deadline = time.monotonic() + START_TIMEOUT
            while not self.server.started and self.thread.is_alive():
                if time.monotonic() > deadline:
                    break
                time.sleep(0.005)
            if not self.server.started:
                self.server.should_exit = True
                self.thread.join(timeout=STOP_TIMEOUT)
                ended = not self.thread.is_alive()
                raise RuntimeError(
                    f"the mock on port {self.port} did not start: "
                    + ("its thread ended" if ended else f"not within {START_TIMEOUT:g} s")
                )
        except BaseException:
            # The port is given back whatever became of the server's thread.
            listener.close()
            raise

    @property
    def url(self) -> str:
        """Where the mock listens: a client's `base_url`, without a version in it."""
        return f"http://{HOST}:{self.port}"

    def requests(
        self,
        *,
        tag: str | None = None,
        label: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """The request log, oldest first, as `GET /stuntllm/requests` gives its entries.

        Narrowed to a tag or a label, and keeping the last `limit` entries when there is one.
        A mock started with `log=False` keeps none.

        A request whose answer a client of this thread has read in full is in it: the server
        writes the entry on its own thread, and this waits for the last of those.
        """
        self._settled()
        return self.app.request_log(tag=tag, label=label, limit=limit)

    def reset(self) -> None:
        """Forget every request received, every fault spent, every job and every file, as
        `POST /stuntllm/reset` does. An answer already sent is written to the log first, so
        that it is forgotten and does not turn up after."""
        self._settled()
        self.app.reset()

    def _settled(self) -> None:
        """Wait for every request noted as sent to be written to the log.

        The server notes a request just before the last of its answer goes out and writes its
        entry when the answer is done, on the server's thread. A client on this thread can have
        read the whole answer in between. So an entry that is noted is about to be there, and
        waiting for the notes is never waiting for an answer that is still in progress.
        """
        deadline = time.monotonic() + SETTLE_TIMEOUT
        while self.app.recorder.pending and self.thread.is_alive():
            if time.monotonic() > deadline:
                return
            time.sleep(0.001)

    def stop(self) -> None:
        """Stop the server, wait for its thread to end and free the port.

        Stopping a mock that is already stopped does nothing.
        """
        self.server.should_exit = True
        self.thread.join(timeout=STOP_TIMEOUT)
        # The server closes the port as it shuts down. Closing it again is for a thread that
        # did not get that far, and closing a closed socket is nothing.
        self._listener.close()
        if self.thread.is_alive():
            raise RuntimeError(
                f"the mock on port {self.port} did not stop within {STOP_TIMEOUT:g} s"
            )

    def __enter__(self) -> Running:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()


def running(
    codecs: Sequence[Codec] | None = None,
    *,
    log: bool = True,
    log_capacity: int = CAPACITY,
    quiet: bool = False,
    log_level: str = DEFAULT_LOG_LEVEL,
    defaults: Mapping[str, object] | None = None,
    body_limit: int = BODY_LIMIT,
    log_file: str | None = None,
    preset: str | None = None,
    providers: Mapping[str, object] | None = None,
    usage: Mapping[str, object] | None = None,
    model_map: Mapping[str, object] | None = None,
    partition_by_credential: bool | None = None,
    accept_vendor_signatures: bool | None = None,
) -> Running:
    """The mock on a free port of the loopback, on a thread of this process.

    It serves every registered protocol, or `codecs` alone. The keyword arguments are what
    the command is run with: `log` keeps the request log or not, as `--no-log` turns it off,
    and `log_capacity` is how many requests it keeps; `quiet` prints no line per request, as
    `-q` does; `log_level` is uvicorn's own log level, as `--log-level` sets it.

    `defaults` is what a configuration file's `[defaults]` table holds: the directive keys a
    request gets wherever its own directive lacks one. They are checked here, so a bad key
    is reported where the mock is started and not by the first request. A bad key raises
    `DirectiveError`.

    What stands the mock in for vendors is what the configuration file holds: `preset` names
    one the package ships, as `--preset` does; `providers`, `usage` and `model_map` are the
    file's tables of those names, as `tomllib` reads them; `body_limit` and `log_file` are the
    request log's own keys, and `partition_by_credential` takes each API key for an account of
    its own, and `accept_vendor_signatures` takes a thinking block a real vendor signed. They
    are checked as the file's are, and a bad one raises
    `ConfigError` before anything listens.
    """
    document: dict[str, object] = {
        key: value
        for key, value in (
            ("body_limit", body_limit),
            ("log_file", log_file),
            ("providers", providers),
            ("usage", usage),
            ("model_map", model_map),
            ("preset", preset),
            ("partition_by_credential", partition_by_credential),
            ("accept_vendor_signatures", accept_vendor_signatures),
        )
        if value is not None
    }
    held = check_document(with_preset(document, "running()"), "running()")
    try:
        app = build_app(
            codecs,
            recorder=Recorder(
                enabled=log,
                capacity=log_capacity,
                body_limit=held["body_limit"],
                log_file=held.get("log_file"),
            ),
            access_log=not quiet,
            defaults=defaults,
            vendors=held.get("vendors"),
            partition_by_credential=held.get("partition_by_credential", False),
            accept_vendor_signatures=held.get("accept_vendor_signatures", False),
        )
    except ProviderError as error:
        # A provider the server cannot answer for is said where the mock is started.
        raise ConfigError("running()", error.problem) from None
    return Running(app, log_level=log_level)


__all__ = ["Running", "running"]
