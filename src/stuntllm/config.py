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

The file also stands the mock in for vendors. `[providers.NAME]` tables declare them, each
under a prefix of the request's label, with the models it knows (`stuntllm.vendors`); a
`[usage]` table says what a request with no directive is answered with; `[model_map]` names
the file LiteLLM's public model map is read from; `log_file` appends every entry of the
request log to a file, and `body_limit` says how many bytes of a request body the log keeps.
`preset` names a configuration the package ships, whose keys the file's own then beat.

A key the file does not know is an error that names it, as an unknown key of a directive is.
Nothing is read that was not named: no environment variable but `STUNTLLM_CONFIG` here and the
command's own `STUNTLLM_*` variables (`stuntllm.cli`), and no file in any default place.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from stuntllm.core.directives import DirectiveError, parse_defaults
from stuntllm.core.recorder import BODY_LIMIT, CAPACITY
from stuntllm.presets import PRESETS, preset_document
from stuntllm.vendors.models import TableError, Vendors
from stuntllm.vendors.tables import parse_model_map, parse_providers, parse_usage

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

OPTION_KEYS = (
    "host",
    "port",
    "log",
    "log_capacity",
    "quiet",
    "log_level",
    "body_limit",
    "log_file",
    "partition_by_credential",
    "accept_vendor_signatures",
)
"""The file's keys that each hold one value: what the flags hold, the request log's own
(`body_limit`, `log_file`), and `partition_by_credential` and `accept_vendor_signatures`, which
no flag sets. The tables are `defaults`, `providers`, `usage` and `model_map`, and `preset`
names one the package ships."""

TABLES = ("defaults", "providers", "usage", "model_map")

KEYS = (*OPTION_KEYS, *TABLES, "preset")
"""Every key the file knows."""

HIGHEST_PORT = 65535


class ConfigError(Exception):
    """A configuration that could not be used.

    `path` is the file, or what else the configuration came from, and `problem` what is wrong
    with it. A problem with one key names that key.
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
    None when there are none. The vendors are the file's `[providers.*]` tables under its
    `[usage]`, or none.
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    log: bool = True
    log_capacity: int = CAPACITY
    quiet: bool = False
    log_level: str = DEFAULT_LOG_LEVEL
    defaults: Mapping[str, object] | None = None
    body_limit: int = BODY_LIMIT
    log_file: str | None = None
    partition_by_credential: bool = False
    accept_vendor_signatures: bool = False
    vendors: Vendors = field(default_factory=Vendors)


def config_path(given: str | None, env: Mapping[str, str] | None = None) -> str | None:
    """The file to read: the one `--config` names, else the one `STUNTLLM_CONFIG` names, else
    none. A value that is empty or only blanks names none."""
    named = given if given is not None else (os.environ if env is None else env).get(ENV_NAME)
    if named is None or not named.strip():
        return None
    return named


def load_config(
    path: str | os.PathLike[str] | None, *, preset: str | None = None
) -> dict[str, Any]:
    """Read a configuration file and check it, under the keys it knows.

    A key the file leaves out is left out here too, so that it keeps its built-in default.
    A file that cannot be read or is not valid TOML, a key the file does not know, a value of
    the wrong kind and a bad `[defaults]` table raise `ConfigError`.

    `preset` is the preset the command line names, which beats one the file names. A preset's
    document is laid under the file's own, the file's keys winning table by table. No file
    named and a preset is: the preset alone is the configuration.
    """
    name = os.fspath(path) if path is not None else None
    document = _read(name)
    own = document.get("preset")
    named = preset if preset is not None else own
    source = _source(name, named if isinstance(named, str) else None)
    document = with_preset(document, source, preset)
    return check_document(document, source)


def with_preset(
    document: Mapping[str, Any], source: str, named: str | None = None
) -> dict[str, Any]:
    """A document under the preset it names, the document's own keys winning table by table.

    `named` is a preset named from outside the document, as `--preset` names one on the
    command line; it beats the document's own `preset`. The document that comes back names
    the preset it was laid under, whichever named it, or none when none was. `source` is what
    a problem with the `preset` key is reported against.
    """
    own = document.get("preset")
    if own is not None and not isinstance(own, str):
        raise ConfigError(source, f"preset: expected a name, got {own!r}")
    chosen = named if named is not None else own
    if chosen is None:
        return dict(document)
    shipped = preset_document(chosen)
    if shipped is None:
        known = ", ".join(repr(name) for name in PRESETS)
        listed = f" (the presets are {known})" if known else " (no preset is shipped)"
        raise ConfigError(source, f"preset: no preset is named {chosen!r}{listed}")
    return {"preset": chosen, **_overlay(shipped, document)}


def _source(path: str | None, preset: str | None) -> str:
    """What a problem is reported against: the file, else the preset, else nothing named."""
    if path is not None:
        return path
    return f"the preset {preset!r}" if preset is not None else "the built-in defaults"


def _read(path: str | None) -> dict[str, Any]:
    """The file's document, or an empty one when no file is named."""
    if path is None:
        return {}
    try:
        with open(path, "rb") as source:
            document = tomllib.load(source)
    except OSError as error:
        raise ConfigError(path, f"could not be read: {error.strerror or error}") from None
    except ValueError as error:
        # Not valid TOML, or text that is not UTF-8.
        raise ConfigError(path, f"not valid TOML: {error}") from None
    return document


def _overlay(under: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """A preset's document under a file's: the file's keys win, and a table key by key."""
    merged: dict[str, Any] = dict(under)
    for key, value in over.items():
        below = merged.get(key)
        if isinstance(below, Mapping) and isinstance(value, Mapping):
            merged[key] = _overlay(below, value)
        else:
            merged[key] = value
    return merged


def check_document(document: Mapping[str, Any], source: str) -> dict[str, Any]:
    """A document's keys, each checked to be what its key takes.

    This is what `load_config` does with a file once it is read, and what `running()` does
    with what a test passes it, so the two check a configuration the same way.
    """
    if unknown := sorted(set(document) - set(KEYS)):
        listed = ", ".join(repr(key) for key in unknown)
        raise ConfigError(
            source, f"unknown key {listed}" if len(unknown) == 1 else f"unknown keys {listed}"
        )
    held: dict[str, Any] = {}
    for key in OPTION_KEYS:
        if key in document:
            held[key] = _checked(source, key, document[key])
    if "defaults" in document:
        try:
            held["defaults"] = parse_defaults(document["defaults"])
        except DirectiveError as error:
            raise ConfigError(source, f"[defaults]: {error.problem}") from None
    if any(table in document for table in ("providers", "usage", "model_map")):
        try:
            model_map = parse_model_map(document.get("model_map", {}))
            providers = parse_providers(document.get("providers", {}), model_map)
            usage = parse_usage(document.get("usage", {}))
        except TableError as error:
            raise ConfigError(source, error.problem) from None
        held["vendors"] = Vendors(providers=providers, usage=usage)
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
    if key in ("port", "log_capacity", "body_limit"):
        # In Python a bool is an int: in TOML it is not a number.
        if isinstance(value, bool) or not isinstance(value, int):
            return "expected a whole number"
        if key == "port":
            return (
                None if 0 <= value <= HIGHEST_PORT else f"expected a port from 0 to {HIGHEST_PORT}"
            )
        if key == "body_limit":
            return None if value >= 1 else "expected a whole number, 1 or more"
        return None if value >= 0 else "expected a whole number, 0 or more"
    if key in ("log", "quiet", "partition_by_credential", "accept_vendor_signatures"):
        return None if isinstance(value, bool) else "expected true or false"
    if key == "log_file":
        return None if isinstance(value, str) and value.strip() else "expected a file's name"
    assert key == "log_level"
    levels = ", ".join(LEVELS)
    return None if value in LEVELS else f"expected one of {levels}"


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_LOG_LEVEL",
    "DEFAULT_PORT",
    "ENV_NAME",
    "KEYS",
    "LEVELS",
    "OPTION_KEYS",
    "TABLES",
    "ConfigError",
    "Settings",
    "check_document",
    "config_path",
    "load_config",
    "with_preset",
]
