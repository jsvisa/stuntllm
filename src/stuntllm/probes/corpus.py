"""The samples: the ones the package ships, and a directory of recorded ones laid over them.

A sample file says which `protocol` it is of, where it comes from (`source`), and holds named
`samples`. The package's own are written from documentation and marked `"pinned": false`.
Recorded ones are kept outside this repository: a directory of files in the same format, given
with `--samples` or `STUNTLLM_SAMPLES`, each marked pinned and saying what recorded it. A
sample there is used in place of the package's one of the same protocol and name.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ENVIRONMENT = "STUNTLLM_SAMPLES"

RECORDED = ("date", "model", "sdk", "probe_set", "sanitizer")
"""What `source.recorded` of a pinned file says, each a non-empty string."""


class SamplesError(ValueError):
    """A sample file that cannot be used; the message names it."""


def given(directory: str | Path | None = None) -> Path | None:
    """The private samples' directory: the one given, else the environment's, else none."""
    chosen = directory or os.environ.get(ENVIRONMENT)
    if not chosen:
        return None
    path = Path(chosen)
    if not path.is_dir():
        raise SamplesError(f"{path}: the samples are a directory, and this is none")
    return path


def check_source(source: Mapping[str, Any]) -> None:
    """A sample is pinned exactly when it was recorded, and a recording says what made it."""
    pinned = source.get("pinned")
    if pinned is False and source.get("kind") == "documentation":
        return
    recorded = source.get("recorded")
    if pinned is not True or not isinstance(recorded, dict):
        raise SamplesError(f"neither documentation nor a pinned recording: {dict(source)}")
    missing = [
        key for key in RECORDED if not (isinstance(recorded.get(key), str) and recorded[key])
    ]
    if missing:
        raise SamplesError(f"source.recorded lacks {', '.join(missing)}")


def private(directory: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Every sample under a directory by `(protocol, name)`, each with its file's `source`."""
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(directory.rglob("*.json")):
        try:
            document = json.loads(path.read_text())
            protocol, source = document["protocol"], document["source"]
            check_source(source)
            if source["pinned"] is not True:
                raise SamplesError('a file of this directory is marked "pinned": true')
            for sample in document["samples"]:
                key = (protocol, sample["name"])
                if key in found:
                    raise SamplesError(f"{key[0]} already has a sample named {key[1]!r}")
                found[key] = {**sample, "source": source}
        except SamplesError as error:
            raise SamplesError(f"{path}: {error}") from error
        except (ValueError, KeyError, TypeError) as error:
            raise SamplesError(f"{path}: not a sample file: {error!r}") from error
    return found


def load(package: Path, name: str, directory: str | Path | None = None) -> dict[str, Any]:
    """A codec's sample file, with the private samples of the same names laid over it.

    A replaced sample carries its own `source`; the others are the document's.
    """
    document: dict[str, Any] = json.loads((package / "samples" / f"{name}.json").read_text())
    found = given(directory)
    if found is not None:
        overlay = private(found)
        document["samples"] = [
            overlay.get((document["protocol"], sample["name"]), sample)
            for sample in document["samples"]
        ]
    return document


def source_of(document: Mapping[str, Any], sample: Mapping[str, Any]) -> Mapping[str, Any]:
    source: Mapping[str, Any] = sample.get("source", document["source"])
    return source
