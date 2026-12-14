"""The vendor configurations the package ships, each loaded by its name.

`stuntllm --preset vendors`, or `preset = "vendors"` in a configuration file, starts with the
tables of `vendors.toml`: providers for the common vendors, their models and what each takes.
It is the worked example of the configuration, and a gateway team's vendor stand-in in one
flag. The keys of a configuration file given beside a preset win over the preset's, table by
table; the flag's preset is the one loaded when a file names another.
"""

from __future__ import annotations

import tomllib
from typing import Any

from stuntllm.vendors.models import TableError

PRESETS: tuple[str, ...] = ("vendors",)
"""Every preset the package ships, by the name it is loaded under."""


def preset_document(name: str) -> dict[str, Any] | None:
    """The document of a preset as `tomllib` reads a file's. None when the package ships no
    preset of that name. One that cannot be read raises `TableError`."""
    if name not in PRESETS:
        return None
    from importlib.resources import files

    try:
        source = files("stuntllm.presets").joinpath(f"{name}.toml").read_bytes()
    except OSError as error:
        raise TableError(f"could not be read: {error.strerror or error}") from None
    try:
        return tomllib.loads(source.decode("utf-8"))
    except ValueError as error:
        raise TableError(f"not valid TOML: {error}") from None
