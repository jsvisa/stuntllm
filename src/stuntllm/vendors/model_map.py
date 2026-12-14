"""LiteLLM's public model map, read from a file: where a model's flags start.

LiteLLM publishes `model_prices_and_context_window.json`, one entry per model with its limits
and its `supports_*` flags. A configuration names that file in `[model_map]`, and a model
table names an entry with `map`: the entry's flags are the model's, and any flag the table
sets itself wins. The file is read from where the configuration names it and from nowhere
else: the mock fetches nothing when it starts.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from stuntllm.vendors.models import Flag, TableError

LIMITS = ("max_input_tokens", "max_output_tokens")
"""The entry's limits that are the model's own."""


@dataclass(frozen=True)
class ModelMap:
    """The entries of a model map, each the object its key names."""

    entries: Mapping[str, Mapping[str, Any]]
    source: str
    """The file the entries were read from."""

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ModelMap:
        """The map in a file. One that cannot be read or is not a JSON object of objects
        raises `TableError`."""
        name = os.fspath(path)
        try:
            with open(path, encoding="utf-8") as source:
                document = json.load(source)
        except OSError as error:
            raise TableError(f"could not be read: {error.strerror or error}") from None
        except ValueError as error:
            raise TableError(f"not valid JSON: {error}") from None
        if not isinstance(document, dict):
            raise TableError("expected a JSON object of entries, one per model")
        entries = {
            key: value
            for key, value in document.items()
            if isinstance(key, str) and isinstance(value, dict)
        }
        return cls(entries=entries, source=name)

    def flags_of(self, entry: str, where: str) -> dict[str, Flag]:
        """The flags of one entry: every `supports_*` that is true or false, and the two
        limits. An entry the map does not have raises `TableError` naming it."""
        found = self.entries.get(entry)
        if found is None:
            raise TableError(f"{where}: map: the model map has no entry {entry!r}")
        flags: dict[str, Flag] = {
            key: value for key, value in found.items() if _is_switch(key, value)
        }
        for key in LIMITS:
            value = found.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                flags[key] = value
        return flags


def _is_switch(key: object, value: object) -> bool:
    return isinstance(key, str) and key.startswith("supports_") and isinstance(value, bool)
