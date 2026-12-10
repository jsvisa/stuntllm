"""An optional configuration file for the `stuntllm` command.

    stuntllm --config stuntllm.toml

The file is TOML and holds what the command's flags hold: the address and the port to listen
on, whether the request log is kept and how many requests it keeps, whether a line is printed
per request, and the server's own log level. A flag given on the command line beats the file's
key for it, and the file beats the built-in default. The file may also be named by the
environment variable `STUNTLLM_CONFIG`, which `--config` beats.

A `[defaults]` table holds the keys of a directive. Every request gets them wherever its own
directive lacks a key: a request that carries a directive keeps its own values, key by key,
and one that carries none gets all of them.

    host = "0.0.0.0"
    port = 8000
    log = false
    log_capacity = 10000
    quiet = true
    log_level = "info"

    [defaults]
    input = 100
    text = "pong"

A key the file does not know is an error that names it, as an unknown key of a directive is.
Nothing is read that was not named: no environment variable but `STUNTLLM_CONFIG`, and no file
in any default place.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from stuntllm.core.directives import DirectiveError, parse_defaults
from stuntllm.core.recorder import CAPACITY

ENV_NAME = "STUNTLLM_CONFIG"
"""The environment variable that names the file, when `--config` does not."""

DEFAULT_HOST = "127.0.0.1"
"""The server listens on loopback unless told otherwise: its log keeps request bodies."""

DEFAULT_PORT = 8000
"""The port the server listens on unless told otherwise."""

DEFAULT_LOG_LEVEL = "warning"
"""The server's own log level unless told otherwise."""

LEVELS = ("critical", "error", "warning", "info", "debug", "trace")
"""The server's own log levels, as uvicorn names them and as `--log-level` lists them."""

OPTION_KEYS = ("host", "port", "log", "log_capacity", "quiet", "log_level")
"""The file's keys for what the flags hold. `defaults` is the seventh key, a table."""

HIGHEST_PORT = 65535


class ConfigError(Exception):
    """A configuration file that could not be used.

    `path` is the file and `problem` what is wrong with it. A problem with one key names
    that key.
    """

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path}: {problem}")
        self.path = path
        self.problem = problem


@dataclass(frozen=True)
class Settings:
    """What one run of the command is configured with.

    Each field is a flag's value once the command line and the file have been combined. The
    defaults are what the file's `[defaults]` holds, as `parse_defaults` checked them, or
    None when there are none.
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    log: bool = True
    log_capacity: int = CAPACITY
    quiet: bool = False
    log_level: str = DEFAULT_LOG_LEVEL
    defaults: Mapping[str, object] | None = None


def config_path(given: str | None, env: Mapping[str, str] | None = None) -> str | None:
    """The file to read: the one `--config` names, else the one `STUNTLLM_CONFIG` names, else
    none. A value that is empty or only blanks names none."""
    named = given if given is not None else (os.environ if env is None else env).get(ENV_NAME)
    if named is None or not named.strip():
        return None
    return named


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a configuration file and check it, under the keys it knows.

    A key the file leaves out is left out here too, so that it keeps its built-in default.
    A file that cannot be read or is not valid TOML, a key the file does not know, a value of
    the wrong kind and a bad `[defaults]` table raise `ConfigError`.
    """
    name = os.fspath(path)
    try:
        with open(path, "rb") as source:
            document = tomllib.load(source)
    except OSError as error:
        raise ConfigError(name, f"could not be read: {error.strerror or error}") from None
    except ValueError as error:
        # Not valid TOML, or text that is not UTF-8.
        raise ConfigError(name, f"not valid TOML: {error}") from None
    unknown = sorted(set(document) - {*OPTION_KEYS, "defaults"})
    if unknown:
        listed = ", ".join(repr(key) for key in unknown)
        raise ConfigError(
            name, f"unknown key {listed}" if len(unknown) == 1 else f"unknown keys {listed}"
        )
    held: dict[str, Any] = {}
    for key in OPTION_KEYS:
        if key in document:
            held[key] = _checked(name, key, document[key])
    if "defaults" in document:
        try:
            held["defaults"] = parse_defaults(document["defaults"])
        except DirectiveError as error:
            raise ConfigError(name, f"[defaults]: {error.problem}") from None
    return held


def _checked(path: str, key: str, value: object) -> Any:
    """One value of the file, checked to be what its key takes, or `ConfigError` saying so."""
    problem = _problem(key, value)
    if problem is not None:
        raise ConfigError(path, f"{key}: {problem}, got {value!r}")
    return value


def _problem(key: str, value: object) -> str | None:
    """What is wrong with a value, or None: the value is what its key takes."""
    if key == "host":
        return None if isinstance(value, str) else "expected text"
    if key in ("port", "log_capacity"):
        # In Python a bool is an int: in TOML it is not a number.
        if isinstance(value, bool) or not isinstance(value, int):
            return "expected a whole number"
        if key == "port":
            return (
                None if 0 <= value <= HIGHEST_PORT else f"expected a port from 0 to {HIGHEST_PORT}"
            )
        return None if value >= 0 else "expected a whole number, 0 or more"
    if key in ("log", "quiet"):
        return None if isinstance(value, bool) else "expected true or false"
    assert key == "log_level"
    levels = ", ".join(LEVELS)
    return None if value in LEVELS else f"expected one of {levels}"


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_LOG_LEVEL",
    "DEFAULT_PORT",
    "ENV_NAME",
    "LEVELS",
    "OPTION_KEYS",
    "ConfigError",
    "Settings",
    "config_path",
    "load_config",
]
