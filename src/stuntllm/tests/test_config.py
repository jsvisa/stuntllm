"""config: the optional configuration file of the `stuntllm` command, and what beats what."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from stuntllm.cli import build_parser, settings_for
from stuntllm.config import ENV_NAME, ConfigError, Settings, config_path, load_config
from stuntllm.core.recorder import BODY_LIMIT
from stuntllm.vendors.models import Usage, Vendors

CHAT = "/v1/chat/completions"

EVERYTHING = """\
host = "0.0.0.0"
port = 8001
log = false
log_capacity = 10000
quiet = true
log_level = "info"

[defaults]
input = 100
text = "pong"
"""


def flags(*given: str) -> argparse.Namespace:
    return build_parser().parse_args(given)


def written(tmp_path: Path, text: str, name: str = "stuntllm.toml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def chat(*, directive: str | None = None) -> dict[str, object]:
    content = "hi" if directive is None else f"hi [[stuntllm:{directive}]]"
    return {"model": "gpt-4o", "messages": [{"role": "user", "content": content}]}


def said(client: httpx.Client, **body: object) -> str:
    answer: dict[str, object] = client.post(CHAT, json=body).json()
    choices = answer["choices"]
    assert isinstance(choices, list)
    message = choices[0]["message"]
    assert isinstance(message, dict)
    content = message["content"]
    assert isinstance(content, str)
    return content


# --- reading the file ---


def test_a_file_holds_what_the_flags_hold_and_a_defaults_table(tmp_path: Path) -> None:
    loaded = load_config(written(tmp_path, EVERYTHING))
    assert loaded == {
        "host": "0.0.0.0",
        "port": 8001,
        "log": False,
        "log_capacity": 10000,
        "quiet": True,
        "log_level": "info",
        "defaults": {"input": 100, "text": "pong"},
    }
    # It is what one run is configured with, key for key.
    assert Settings(**loaded) == Settings(
        "0.0.0.0", 8001, False, 10000, True, "info", {"input": 100, "text": "pong"}
    )


def test_a_key_the_file_leaves_out_is_left_out(tmp_path: Path) -> None:
    assert load_config(written(tmp_path, "port = 0\n")) == {"port": 0}
    assert load_config(written(tmp_path, "", "empty.toml")) == {}
    # An empty table is no default at all.
    assert load_config(written(tmp_path, "[defaults]\n")) == {"defaults": {}}


def test_a_commented_file_holds_nothing(tmp_path: Path) -> None:
    text = "# A comment is not a key.\n\n# [defaults]\n# input = 1\n"
    assert load_config(written(tmp_path, text)) == {}


def test_several_unknown_keys_are_all_named(tmp_path: Path) -> None:
    text = "b = 1\na = 2\n"
    with pytest.raises(ConfigError) as raised:
        load_config(written(tmp_path, text))
    assert raised.value.problem == "unknown keys 'a', 'b'"


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("logg = false\n", "unknown key 'logg'"),
        ('port = "8000"\n', "port: expected a whole number, got '8000'"),
        ("port = true\n", "port: expected a whole number, got True"),
        ("port = 70000\n", "port: expected a port from 0 to 65535, got 70000"),
        ("port = -1\n", "port: expected a port from 0 to 65535, got -1"),
        ("host = 8000\n", "host: expected text, got 8000"),
        ('log = "yes"\n', "log: expected true or false, got 'yes'"),
        ("quiet = 1\n", "quiet: expected true or false, got 1"),
        ("log_capacity = -5\n", "log_capacity: expected a whole number, 0 or more, got -5"),
        ("log_capacity = 2.5\n", "log_capacity: expected a whole number, got 2.5"),
        (
            'log_level = "loud"\n',
            "log_level: expected one of critical, error, warning, info, debug, trace, got 'loud'",
        ),
        ("[defaults]\nnope = 1\n", "[defaults]: nope: Extra inputs are not permitted"),
        ('[defaults]\ninput = "many"\n', "[defaults]: input: Input should be a valid integer"),
        ("defaults = 1\n", "[defaults]: the directive must be a JSON object"),
        ("port = [1\n", "not valid TOML: Unclosed array (at end of document)"),
    ],
)
def test_a_file_that_cannot_be_used_names_the_key(tmp_path: Path, text: str, problem: str) -> None:
    path = written(tmp_path, text)
    with pytest.raises(ConfigError) as raised:
        load_config(path)
    # The file, then what is wrong with it, on one line.
    assert str(raised.value) == f"{path}: {problem}"


def test_a_file_that_is_not_there(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not be read: No such file or directory"):
        load_config(tmp_path / "nowhere.toml")
    with pytest.raises(ConfigError, match="could not be read"):
        load_config(tmp_path)


# --- standing in for vendors ---


STANDING_IN = """\
log_capacity = 20000
body_limit = 1024
log_file = "requests.jsonl"

[usage]
output = 300

[providers.anthropic]
prefix = "anthropic"
protocols = ["anthropic_messages"]

[providers.anthropic.models."claude-test"]
aliases = ["claude-alias"]

[providers.anthropic.usage]
reasoning_share = 0.25
"""
"""A file that declares a vendor: its prefix, a protocol, a model and what requests are
answered with."""


def test_a_file_declares_providers_and_what_they_are_answered_with(tmp_path: Path) -> None:
    loaded = load_config(written(tmp_path, STANDING_IN))
    vendors = loaded["vendors"]
    assert (loaded["body_limit"], loaded["log_file"]) == (1024, "requests.jsonl")
    assert vendors.declared is True
    (provider,) = vendors.providers
    assert (provider.name, provider.prefix, provider.protocols) == (
        "anthropic",
        "anthropic",
        ("anthropic_messages",),
    )
    assert provider.models[0].aliases == ("claude-alias",)
    # The file's table, under the provider's.
    assert vendors.usage_for(provider, provider.models[0]) == Usage(
        output=300, reasoning_share=0.25
    )
    # It is what one run is configured with.
    settings = Settings(**loaded)
    assert settings.vendors is vendors
    assert (settings.body_limit, settings.log_file) == (1024, "requests.jsonl")


def test_with_no_vendors_declared_the_log_keys_keep_their_defaults(tmp_path: Path) -> None:
    assert Settings(**load_config(written(tmp_path, ""))) == Settings()
    assert Settings().vendors == Vendors()
    assert Settings().body_limit == BODY_LIMIT
    assert Settings().log_file is None


def test_a_preset_that_is_not_shipped_is_an_error_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as raised:
        load_config(written(tmp_path, 'preset = "nope"\n'))
    assert str(raised.value).startswith(
        f"{tmp_path / 'stuntllm.toml'}: preset: no preset is named 'nope'"
    )
    with pytest.raises(ConfigError, match=r"^the preset 'nope': preset: no preset is named"):
        load_config(None, preset="nope")


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("body_limit = 0\n", "body_limit: expected a whole number, 1 or more, got 0"),
        ('body_limit = "big"\n', "body_limit: expected a whole number, got 'big'"),
        ('log_file = ""\n', "log_file: expected a file's name, got ''"),
        ("log_file = 1\n", "log_file: expected a file's name, got 1"),
        ("preset = 1\n", "preset: expected a name, got 1"),
        ('[providers.a]\nprotocols = ["x"]\n', "[providers.a]: prefix: Field required"),
        ('[providers.a]\nprefix = "a"\n', "[providers.a]: protocols: Field required"),
        ("[providers.a]\nnope = 1\n", "[providers.a]: unknown key 'nope'"),
        (
            '[providers.a]\nprefix = "a"\nprotocols = ["x"]\n[providers.a.models."m"]\nnope = 1\n',
            "[providers.a.models.\"m\"]: unknown key 'nope'",
        ),
        ("[usage]\nnope = 1\n", "[usage]: unknown key 'nope'"),
        ("[model_map]\nnope = 1\n", "[model_map]: unknown key 'nope'"),
        (
            '[model_map]\nlitellm = "nowhere.json"\n',
            "[model_map]: litellm: could not be read: No such file or directory",
        ),
    ],
)
def test_a_vendor_table_that_cannot_be_used_names_the_key(
    tmp_path: Path, text: str, problem: str
) -> None:
    path = written(tmp_path, text)
    with pytest.raises(ConfigError) as raised:
        load_config(path)
    assert str(raised.value) == f"{path}: {problem}"


# --- which file is read ---


def test_the_file_is_named_by_the_flag_or_by_the_variable() -> None:
    variable = {ENV_NAME: "from-the-variable.toml"}
    assert config_path(None, {}) is None
    # A variable that is empty or only blanks names none.
    assert config_path(None, {ENV_NAME: "  "}) is None
    assert config_path(None, variable) == "from-the-variable.toml"
    assert config_path("from-the-flag.toml", variable) == "from-the-flag.toml"
    # A flag that is given beats the variable, even where it names no file.
    assert config_path(" ", variable) is None


# --- what beats what ---


def test_a_flag_beats_the_file_and_the_file_beats_the_default(tmp_path: Path) -> None:
    config = load_config(written(tmp_path, EVERYTHING))
    defaults = {"input": 100, "text": "pong"}
    assert settings_for(config, flags()) == Settings(
        "0.0.0.0", 8001, False, 10000, True, "info", defaults
    )
    beaten = settings_for(
        config, flags("--host", "127.0.0.1", "--port", "0", "--log-level", "debug")
    )
    assert beaten == Settings("127.0.0.1", 0, False, 10000, True, "debug", defaults)


def test_no_log_beats_a_file_that_keeps_the_log(tmp_path: Path) -> None:
    config = load_config(written(tmp_path, "log = true\nquiet = false\n"))
    kept = settings_for(config, flags())
    assert (kept.log, kept.quiet) == (True, False)
    beaten = settings_for(config, flags("--no-log", "-q"))
    assert (beaten.log, beaten.quiet) == (False, True)


def test_the_log_size_is_the_file_s(tmp_path: Path) -> None:
    """No flag holds it: the file is the only place it is given, past the built-in 1000."""
    assert settings_for(None, flags()).log_capacity == 1000
    assert (
        settings_for(load_config(written(tmp_path, "log_capacity = 5\n")), flags()).log_capacity
        == 5
    )


def test_with_no_file_the_flags_are_what_the_command_runs_with() -> None:
    assert settings_for(None, flags()) == Settings()
    assert settings_for(None, flags("--no-log", "-q")) == Settings(log=False, quiet=True)


# --- the command, run as a process ---


@contextmanager
def listening(*arguments: str, variable: str | None = None) -> Iterator[str]:
    """Run the command on a free port and give its base URL, until the block ends."""
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if variable is not None:
        env[ENV_NAME] = variable
    process = subprocess.Popen(
        [sys.executable, "-m", "stuntllm", "--port", "0", *arguments],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        env=env,
    )
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    try:
        assert process.stderr is not None
        first = process.stderr.readline().decode()
        assert first.startswith("stuntllm "), first
        assert " listening on http://" in first, first
        yield first.strip().rsplit(" ", 1)[1]
    finally:
        process.terminate()
        assert process.wait(timeout=15) in (0, -15)
        watchdog.cancel()
        # The pipe is closed here, not left for the garbage collector to close in another test.
        if process.stderr is not None:
            process.stderr.close()


def test_the_command_reads_the_file_the_flag_names(tmp_path: Path) -> None:
    text = 'port = 0\nquiet = true\n\n[defaults]\ntext = "pong"\n'
    path = written(tmp_path, text)
    with (
        listening("--config", str(path)) as base_url,
        httpx.Client(base_url=base_url, timeout=10) as client,
    ):
        assert said(client, **chat()) == "pong"
        # A request's own directive still wins, key by key.
        assert said(client, **chat(directive='{"text": "own"}')) == "own"
        entries = client.get("/stuntllm/requests").json()["requests"]
        assert [entry["channel"] for entry in entries] == ["defaults", "body"]


def test_the_command_reads_the_file_the_variable_names(tmp_path: Path) -> None:
    path = written(tmp_path, '[defaults]\ntext = "from the variable"\n', "variable.toml")
    with (
        listening(variable=str(path)) as base_url,
        httpx.Client(base_url=base_url, timeout=10) as client,
    ):
        assert said(client, **chat()) == "from the variable"


def test_the_flag_beats_the_variable_and_a_flag_beats_the_file(tmp_path: Path) -> None:
    variable = written(tmp_path, '[defaults]\ntext = "from the variable"\n', "variable.toml")
    text = 'port = 8001\n\n[defaults]\ntext = "from the file"\n'
    flag = written(tmp_path, text, "flag.toml")
    with listening("--config", str(flag), variable=str(variable)) as base_url:
        # It listens on the free port the flag asked for, not on the file's.
        assert not base_url.endswith(":8001")
        with httpx.Client(base_url=base_url, timeout=10) as client:
            assert said(client, **chat()) == "from the file"


def test_a_blank_variable_names_no_file(tmp_path: Path) -> None:
    written(tmp_path, '[defaults]\ntext = "never read"\n')
    with (
        listening(variable="  ") as base_url,
        httpx.Client(base_url=base_url, timeout=10) as client,
    ):
        assert said(client, **chat()) == "ok"


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("logg = false\n", "unknown key 'logg'"),
        ("[defaults]\nnope = 1\n", "[defaults]: nope: Extra inputs are not permitted"),
        (
            'log_level = "loud"\n',
            "log_level: expected one of critical, error, warning, info, debug, trace, got 'loud'",
        ),
        ("port = [1\n", "not valid TOML: Unclosed array (at end of document)"),
        ('[providers.a]\nprotocols = ["x"]\n', "[providers.a]: prefix: Field required"),
    ],
)
def test_a_file_that_cannot_be_used_ends_the_command_with_two(
    tmp_path: Path, text: str, problem: str
) -> None:
    path = written(tmp_path, text)
    for named_by_the_variable in (False, True):
        arguments: list[str] = [] if named_by_the_variable else ["--config", str(path)]
        env = dict(os.environ)
        env[ENV_NAME] = str(path) if named_by_the_variable else ""
        run = subprocess.run(
            [sys.executable, "-m", "stuntllm", "--port", "0", *arguments],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        # One line on stderr, the file and the key in it, and nothing on stdout.
        assert run.returncode == 2
        assert run.stderr == f"stuntllm: {path}: {problem}\n"
        assert run.stdout == ""


def test_a_file_that_is_not_there_ends_the_command_with_two(tmp_path: Path) -> None:
    path = tmp_path / "nowhere.toml"
    run = subprocess.run(
        [sys.executable, "-m", "stuntllm", "--config", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 2
    assert run.stderr == f"stuntllm: {path}: could not be read: No such file or directory\n"


def test_the_command_stands_in_and_keeps_a_file_of_it(tmp_path: Path) -> None:
    """Providers, a log file and a body limit in one file, read back as a session would be."""
    log = tmp_path / "requests.jsonl"
    path = written(
        tmp_path,
        f'log_file = "{log}"\nbody_limit = 300\n\n'
        '[providers.anthropic]\nprefix = "anthropic"\nprotocols = ["anthropic_messages"]\n'
        '\n[providers.anthropic.models."claude-plain"]\n',
    )
    body = {
        "model": "claude-plain",
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "word " * 100}],
    }
    with (
        listening("--config", str(path)) as base_url,
        httpx.Client(base_url=base_url, timeout=10) as client,
    ):
        answered = client.post(
            "/anthropic/v1/messages", json=body, headers={"x-api-key": "sk-live-api-key"}
        )
        unprefixed = client.post("/v1/messages", json=body)
    assert answered.status_code == 200
    assert unprefixed.status_code == 404
    written_lines = log.read_text(encoding="utf-8").splitlines()
    assert len(written_lines) == 2
    first, second = (json.loads(line) for line in written_lines)
    assert (first["provider"], first["answer"]["stop"]) == ("anthropic", "end_turn")
    assert first["truncated"] is True
    assert first["body_bytes"] > 300
    assert (second["provider"], second["status"], second["answer"]) == (None, 404, None)
    assert "sk-live" not in log.read_text(encoding="utf-8")


def test_a_provider_serving_a_protocol_this_build_does_not_ends_the_command(
    tmp_path: Path,
) -> None:
    """Checked where the server is built, before anything listens."""
    path = written(tmp_path, '[providers.a]\nprefix = "a"\nprotocols = ["nope"]\n')
    run = subprocess.run(
        [sys.executable, "-m", "stuntllm", "--config", str(path), "--port", "0"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 2
    assert run.stderr == (
        "stuntllm: [providers.a]: protocols: no protocol is named 'nope' among those served\n"
    )
    assert run.stdout == ""


def test_a_log_file_that_cannot_be_opened_ends_the_command_with_two(tmp_path: Path) -> None:
    path = written(tmp_path, f'log_file = "{tmp_path / "nowhere" / "requests.jsonl"}"\n')
    run = subprocess.run(
        [sys.executable, "-m", "stuntllm", "--config", str(path), "--port", "0"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 2
    assert run.stderr == (
        f"stuntllm: {tmp_path / 'nowhere' / 'requests.jsonl'}: log_file: could not be opened: "
        "No such file or directory\n"
    )
