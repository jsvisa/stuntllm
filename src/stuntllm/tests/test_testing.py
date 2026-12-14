"""stuntllm.testing: the mock inside a test process, and its pytest fixture."""

from __future__ import annotations

import gc
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from stuntllm.config import ConfigError
from stuntllm.core.recorder import BODY_LIMIT
from stuntllm.server import build_app
from stuntllm.testing import Running, running
from stuntllm.tests.echo import EchoCodec
from stuntllm.vendors.models import Vendors

CHAT = "/v1/chat/completions"

INNER_TESTS = '''\
"""Written by a test of this package: the fixture, as a test outside it sees it."""

import threading

import httpx

CHAT = "/v1/chat/completions"


def mock_threads() -> list[str]:
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("stuntllm:"))


def test_the_fixture_gives_a_mock(stuntllm):
    assert mock_threads() == [f"stuntllm:{stuntllm.port}"]
    with httpx.Client(base_url=stuntllm.url, timeout=10) as client:
        client.post(CHAT, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert len(stuntllm.requests()) == 1


def test_a_failing_test_stops_its_mock(stuntllm):
    # Only this test's own mock is left: the one before was stopped.
    assert mock_threads() == [f"stuntllm:{stuntllm.port}"]
    assert False, "on purpose"


def test_nothing_is_left():
    print("LEFT", mock_threads())
'''


def chat(tag: str, **directive: Any) -> dict[str, Any]:
    text = "hi [[stuntllm:" + repr({"tag": tag, **directive}).replace("'", '"') + "]]"
    return {"model": "gpt-4o", "messages": [{"role": "user", "content": text}]}


def test_the_readme_example() -> None:
    from openai import OpenAI

    with running() as mock, OpenAI(base_url=mock.url + "/v1", api_key="stuntllm") as gpt:
        answer = gpt.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": 'hi [[stuntllm:{"input": 100, "tag": "t1"}]]'}],
        )
        entry = mock.requests(tag="t1")[0]

    assert answer.choices[0].message.content == "ok"
    assert (entry["path"], entry["tag"], entry["usage"]["input_tokens"]) == (CHAT, "t1", 100)


def test_two_mocks_run_side_by_side() -> None:
    with running() as first, running() as second, httpx.Client(timeout=10) as client:
        client.post(first.url + CHAT, json=chat("one"))
        client.post(second.url + "/dep-9" + CHAT, json=chat("two"))

        assert first.port != second.port
        assert [entry["tag"] for entry in first.requests()] == ["one"]
        assert [(entry["tag"], entry["label"]) for entry in second.requests()] == [("two", "dep-9")]

        first.reset()
        assert first.requests() == []
        assert [entry["tag"] for entry in second.requests()] == ["two"]


def test_the_log_is_what_the_endpoint_answers() -> None:
    with running(log_capacity=3) as mock, httpx.Client(base_url=mock.url, timeout=10) as client:
        for tag in ("a", "b", "a", "c"):
            client.post(CHAT, json=chat(tag))
        over_http = client.get("/stuntllm/requests", params={"tag": "a"}).json()["requests"]

        # Three are kept, the oldest gone.
        assert [entry["id"] for entry in mock.requests()] == [2, 3, 4]
        assert mock.requests(tag="a") == over_http
        assert [entry["id"] for entry in mock.requests(limit=2)] == [3, 4]
        assert mock.requests(label="dep-9") == []
        assert mock.requests(limit=0) == []


def test_a_mock_without_a_log_keeps_none() -> None:
    with running(log=False) as mock, httpx.Client(base_url=mock.url, timeout=10) as client:
        client.post(CHAT, json=chat("one"))

        assert mock.requests() == []
        assert client.get("/stuntllm/requests").json() == {"requests": [], "count": 0}


def test_a_stopped_mock_leaves_no_thread_and_no_port() -> None:
    mock = running()
    port, thread = mock.port, mock.thread
    with httpx.Client(base_url=mock.url, timeout=10) as client:
        assert client.get("/stuntllm/health").json()["ok"] is True

    mock.stop()
    gc.collect()

    assert thread not in threading.enumerate()
    with httpx.Client(timeout=10) as client, pytest.raises(httpx.ConnectError):
        client.get(f"http://127.0.0.1:{port}/stuntllm/health")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    # Stopping again is nothing, and a stopped mock can still be used as a context.
    mock.stop()
    with mock:
        pass


def test_an_application_of_the_test_s_own_runs_on_it() -> None:
    app = build_app([EchoCodec()], access_log=False)
    with Running(app) as running_app:
        assert running_app.app is app
        with httpx.Client(base_url=running_app.url, timeout=10) as client:
            assert client.post("/v1/echo", json={"input": 3}).status_code == 200


def test_a_mock_stands_in_for_the_vendors_a_test_declares(tmp_path: Path) -> None:
    """What the configuration file holds for vendors, `running()` takes the same way."""
    providers = {
        "echo": {
            "prefix": "vendor",
            "protocols": ["echo"],
            "models": {"echo-1": {"usage": {"output": 42}}},
        }
    }
    log_file = tmp_path / "requests.jsonl"
    with running(
        [EchoCodec()],
        providers=providers,
        usage={"output": 300},
        body_limit=99,
        log_file=str(log_file),
    ) as mock:
        vendors = mock.app.vendors
        (provider,) = vendors.providers
        assert (provider.prefix, provider.protocols) == ("vendor", ("echo",))
        # The file's table, under the provider's, under the model's.
        assert vendors.usage_for(provider, provider.models[0]).output == 42
        assert vendors.usage_for(provider).output == 300
        assert (mock.app.recorder.body_limit, mock.app.recorder.log_file) == (99, str(log_file))
    # Nothing declared, and the mock is the one it always was.
    with running() as mock:
        assert mock.app.vendors == Vendors()
        assert mock.app.recorder.body_limit == BODY_LIMIT


def test_a_bad_vendor_table_is_reported_where_the_mock_is_started() -> None:
    """Checked before anything listens, in the words the file's are."""
    with pytest.raises(ConfigError) as raised:
        running(providers={"a": {"protocols": ["echo"]}})
    assert str(raised.value) == "running(): [providers.a]: prefix: Field required"
    with pytest.raises(ConfigError, match=r"no protocol is named 'nope'"):
        running(providers={"a": {"prefix": "a", "protocols": ["nope"]}})
    # A codec the test did not hand the mock is not served either.
    with pytest.raises(ConfigError, match=r"no protocol is named 'anthropic_messages'"):
        running(
            [EchoCodec()],
            providers={"a": {"prefix": "a", "protocols": ["anthropic_messages"]}},
        )
    # A prefix a route would win over is refused the same way: asked under `v1`, the route
    # `/v1/echo` would take the path whole and leave no label.
    with pytest.raises(ConfigError, match=r"prefix: 'v1' is how the route /v1/echo starts"):
        running([EchoCodec()], providers={"a": {"prefix": "v1", "protocols": ["echo"]}})
    with pytest.raises(ConfigError, match="body_limit: expected a whole number, 1 or more"):
        running(body_limit=0)
    with pytest.raises(ConfigError, match=r"\[usage\]: unknown key 'nope'"):
        running(providers={"a": {"prefix": "a", "protocols": ["echo"]}}, usage={"nope": 1})


def test_a_mock_that_did_not_start_gives_its_port_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bind = uvicorn.Config.bind_socket
    taken: list[int] = []

    def noting(config: uvicorn.Config) -> socket.socket:
        listener = bind(config)
        taken.append(listener.getsockname()[1])
        return listener

    def refusing(server: uvicorn.Server, sockets: list[socket.socket] | None = None) -> None:
        return None  # A server that ends at once, as one that failed to start does.

    monkeypatch.setattr(uvicorn.Config, "bind_socket", noting)
    monkeypatch.setattr(uvicorn.Server, "run", refusing)

    with pytest.raises(RuntimeError, match=r"did not start: its thread ended"):
        Running(build_app([EchoCodec()], access_log=False))

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", taken[0]))


def test_an_answer_is_in_the_log_before_its_client_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server writes the entry on its own thread, after a client can have read the whole
    answer. The write is made slow here, so a read that did not wait would miss it."""

    def slowed(finish: Callable[..., None]) -> Callable[..., None]:
        def late(*args: Any, **options: Any) -> None:
            time.sleep(0.05)
            finish(*args, **options)

        return late

    def cut(client: httpx.Client) -> None:
        with pytest.raises(httpx.RemoteProtocolError):
            client.post(CHAT, json=chat("cut", text="x" * 4000, fault="cut"))

    def streamed(client: httpx.Client) -> None:
        with client.stream("POST", CHAT, json={**chat("stream"), "stream": True}) as response:
            response.read()

    sends: list[tuple[Callable[[httpx.Client], None], str, int]] = [
        (lambda client: client.post(CHAT, json=chat("plain")), CHAT, 200),
        (cut, CHAT, 200),
        (lambda client: client.get("/v1/nothing"), "/v1/nothing", 404),
        (lambda client: client.delete(CHAT), CHAT, 405),
        (streamed, CHAT, 200),
    ]
    with running() as mock, httpx.Client(base_url=mock.url, timeout=20) as client:
        monkeypatch.setattr(mock.app.recorder, "finish", slowed(mock.app.recorder.finish))
        for number, (send, path, status) in enumerate(sends, start=1):
            send(client)
            entries = mock.requests()
            assert [(entry["path"], entry["status"]) for entry in entries[-1:]] == [(path, status)]
            assert len(entries) == number


def test_importing_the_api_imports_neither_pytest_nor_a_provider_sdk() -> None:
    outside = "{'pytest', '_pytest', 'openai', 'anthropic', 'cohere', 'boto3', 'google'}"
    loaded_by_the_api = (
        "import sys; import stuntllm.testing; "
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {outside} "
        "or m == 'stuntllm.pytest_plugin'))"
    )
    # The plugin is loaded at the start of every pytest run: it must not load the server there.
    loaded_by_the_plugin = (
        "import sys, pytest; import stuntllm.pytest_plugin; "
        "print('stuntllm.server' in sys.modules, 'stuntllm.testing' in sys.modules)"
    )
    for code, expected in (
        (loaded_by_the_api, "[]"),
        (loaded_by_the_plugin, "False False"),
    ):
        run = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert run.stdout.strip() == expected


def test_this_run_has_the_plugin(pytestconfig: pytest.Config) -> None:
    """The entry point is what gives every pytest run the fixture: it is live in this one."""
    assert pytestconfig.pluginmanager.hasplugin("stuntllm.pytest_plugin")


def test_the_fixture_stops_its_mock_whether_the_test_passes_or_not(tmp_path: Path) -> None:
    (tmp_path / "test_fixture.py").write_text(INNER_TESTS, encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-s",
            "--tb=no",
            "-p",
            "no:cacheprovider",
            "-p",
            "stuntllm.pytest_plugin",
            "test_fixture.py",
        ],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    try:
        assert process.stdout is not None
        output = process.stdout.read()
        assert process.wait(timeout=60) == 1
    finally:
        watchdog.cancel()
        # The pipe is closed here, not left for the garbage collector to close in another test.
        if process.stdout is not None:
            process.stdout.close()

    assert "LEFT []" in output
    assert "1 failed, 2 passed" in output
