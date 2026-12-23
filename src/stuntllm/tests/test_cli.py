"""cli: the `stuntllm` command, run as a process the way a test harness runs it."""

from __future__ import annotations

import subprocess
import sys
import threading

import httpx
import pytest

from stuntllm import __version__
from stuntllm.cli import ENVIRONMENT, build_parser, from_environment, main, settings_for
from stuntllm.config import Settings, config_path


def test_the_default_options() -> None:
    """A flag that was not given is None, so that a configuration file can fill its place."""
    args = build_parser().parse_args([])
    assert (args.host, args.port, args.log_level, args.config) == (None, None, None, None)
    assert (args.no_log, args.quiet) == (None, None)
    # With no file named, the command runs with its built-in defaults.
    assert settings_for(None, args) == Settings()
    assert config_path(args.config, {}) is None


def test_every_option() -> None:
    args = build_parser().parse_args(
        [
            "--config",
            "stuntllm.toml",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
            "--no-log",
            "-q",
            "--log-level",
            "debug",
        ]
    )
    assert (args.host, args.port, args.log_level, args.config) == (
        "0.0.0.0",
        0,
        "debug",
        "stuntllm.toml",
    )
    assert (args.no_log, args.quiet) == (True, True)


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["--version"])
    assert raised.value.code == 0
    assert __version__ in capsys.readouterr().out
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["--help"])
    assert raised.value.code == 0
    shown = capsys.readouterr().out
    assert "--port" in shown
    assert "--config" in shown
    assert "--preset" in shown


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


def settings_under(
    env: dict[str, str], *argv: str, config: dict[str, object] | None = None
) -> Settings:
    args = build_parser().parse_args(list(argv))
    from_environment(args, env)
    return settings_for(config, args)


def test_every_flag_has_a_variable() -> None:
    env = {
        "STUNTLLM_HOST": "0.0.0.0",
        "STUNTLLM_PORT": "0",
        "STUNTLLM_NO_LOG": "1",
        "STUNTLLM_QUIET": "true",
        "STUNTLLM_LOG_LEVEL": "debug",
    }
    assert settings_under(env) == Settings(
        host="0.0.0.0", port=0, log=False, quiet=True, log_level="debug"
    )
    flags = {action.dest for action in build_parser()._actions} - {"help", "version", "config"}
    assert set(ENVIRONMENT) == flags


def test_a_flag_beats_its_variable_and_the_variable_beats_the_file() -> None:
    env = {"STUNTLLM_PORT": "9001", "STUNTLLM_QUIET": "0", "STUNTLLM_NO_LOG": " "}
    file: dict[str, object] = {"port": 9000, "quiet": True, "log": False}
    assert settings_under(env, config=file) == Settings(port=9001, quiet=False, log=False)
    assert settings_under(env, "--port", "9002", "-q", config=file) == Settings(
        port=9002, quiet=True, log=False
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("STUNTLLM_PORT", "eight"),
        ("STUNTLLM_PORT", "65536"),
        ("STUNTLLM_QUIET", "maybe"),
        ("STUNTLLM_LOG_LEVEL", "loud"),
        ("STUNTLLM_PRESET", "nothing"),
    ],
)
def test_a_variable_the_flag_would_not_take_is_named(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(name, value)
    assert main([]) == 2
    assert capsys.readouterr().err.startswith(f"stuntllm: {name}: expected ")


def test_the_address_kubernetes_sets_for_a_service_is_not_a_port(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In a namespace with a Service named `stuntllm`, these are all set."""
    args = build_parser().parse_args([])
    from_environment(
        args,
        {
            "STUNTLLM_PORT": "tcp://10.0.0.1:8000",
            "STUNTLLM_PORT_8000_TCP": "tcp://10.0.0.1:8000",
            "STUNTLLM_PORT_8000_TCP_PORT": "8000",
            "STUNTLLM_SERVICE_HOST": "10.0.0.1",
            "STUNTLLM_SERVICE_PORT": "8000",
        },
    )
    assert (args.port, args.host) == (None, None)
    (line,) = capsys.readouterr().err.splitlines()
    assert "STUNTLLM_PORT" in line
    assert "ignored" in line
