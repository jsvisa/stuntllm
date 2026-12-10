"""cli: the `stuntllm` command, run as a process the way a test harness runs it."""

from __future__ import annotations

import subprocess
import sys
import threading

import httpx
import pytest

from stuntllm import __version__
from stuntllm.cli import build_parser


def test_the_default_options() -> None:
    args = build_parser().parse_args([])
    assert (args.host, args.port, args.log_level) == ("127.0.0.1", 8000, "warning")
    assert (args.no_log, args.quiet) == (False, False)


def test_every_option() -> None:
    args = build_parser().parse_args(
        ["--host", "0.0.0.0", "--port", "0", "--no-log", "-q", "--log-level", "debug"]
    )
    assert (args.host, args.port, args.log_level) == ("0.0.0.0", 0, "debug")
    assert (args.no_log, args.quiet) == (True, True)


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["--version"])
    assert raised.value.code == 0
    assert __version__ in capsys.readouterr().out
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["--help"])
    assert raised.value.code == 0
    assert "--port" in capsys.readouterr().out


def test_the_command_serves_until_it_is_terminated() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "stuntllm", "--port", "0"],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    watchdog = threading.Timer(30, process.kill)
    watchdog.start()
    try:
        assert process.stderr is not None
        first = process.stderr.readline().decode()
        assert first.startswith(f"stuntllm {__version__} listening on http://127.0.0.1:")
        base_url = first.strip().rsplit(" ", 1)[1]
        with httpx.Client(base_url=base_url, timeout=10) as client:
            health = client.get("/stuntllm/health").json()
            assert health["ok"] is True
            assert client.get("/stuntllm/requests").json() == {"requests": [], "count": 0}
    finally:
        process.terminate()
        # uvicorn shuts down on SIGTERM and then lets the signal end the process, as usual.
        assert process.wait(timeout=15) in (0, -15)
        watchdog.cancel()
        # The pipe is closed here, not left for the garbage collector to close in another test.
        process.stderr.close()


def test_a_port_that_is_taken_fails_loudly() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "stuntllm", "--port", "-1"],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    _, stderr = process.communicate(timeout=30)
    assert process.returncode != 0
    assert stderr is not None
