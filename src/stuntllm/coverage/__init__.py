"""The coverage table: per protocol and operation, what the mock does and what has tested it.

The table is generated, never written. What the package itself can say comes from the
registry: every codec's operations and their routes (`Codec.operations`), whether the codec
holds a request of each to the vendor's spec (`Codec.spec_of`), and how many of the
protocol's samples are pinned. Which SDK has parsed an answer and which targets have run
an operation are facts about a test run, so they come from one: `stuntllm.coverage.pytest_plugin`
writes what it saw as observations, and `build` adds them to the table.

    python -m stuntllm.coverage --observed observed.json --out coverage.json

A codec that has no operation is an error, so a protocol cannot be registered and be missing
from the table.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from functools import cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from stuntllm import __version__
from stuntllm.core import models
from stuntllm.protocols.base import Codec
from stuntllm.protocols.registry import default_codecs


class CoverageError(Exception):
    """A table that could not be built, or a file of one that could not be read."""


class _Model(BaseModel):
    model_config = models.STRICT


class Observation(_Model):
    """One operation seen in a test run: an SDK's answer parsed, or a target's request answered."""

    protocol: str
    operation: str
    sdk: str | None = None
    target: str | None = None


class Observations(_Model):
    """What one test run saw: a file."""

    format: Literal[1] = 1
    observations: list[Observation] = Field(default_factory=list)


class Row(_Model):
    """One operation of a protocol."""

    operation: str
    routes: list[str]
    request_spec: bool
    """The codec holds a request of this operation to the vendor's schema."""
    sdks: list[str] = Field(default_factory=list)
    """The official SDKs whose conformance tests got an answer of this operation."""
    targets: list[str] = Field(default_factory=list)
    """The targets whose tests reached this operation."""


class Protocol(_Model):
    """One codec."""

    name: str
    pinned_samples: int
    """How many of the protocol's samples were recorded from a provider: a count, and never
    which or what."""
    operations: list[Row]


class Table(_Model):
    """The whole table."""

    format: Literal[1] = 1
    version: str
    observed: bool
    """Observations of a test run were added. Without them `sdks` and `targets` are empty
    because nothing was looked at, not because nothing was tested."""
    protocols: list[Protocol]

    def summary(self) -> dict[str, int]:
        """The table in four numbers, as `GET /stuntllm/health` gives them."""
        rows = [row for protocol in self.protocols for row in protocol.operations]
        return {
            "protocols": len(self.protocols),
            "operations": len(rows),
            "held_to_a_spec": sum(row.request_spec for row in rows),
            "pinned_samples": sum(protocol.pinned_samples for protocol in self.protocols),
        }


def build(codecs: Sequence[Codec] | None = None, observations: Iterable[Observation] = ()) -> Table:
    """The table of `codecs`, by default every registered protocol, with what was observed."""
    served = default_codecs() if codecs is None else codecs
    seen = list(observations)
    pinned = pinned_samples()
    protocols = []
    for codec in served:
        rows = []
        for operation in codec.operations():
            here = [
                one
                for one in seen
                if one.protocol == codec.name and one.operation == operation.name
            ]
            rows.append(
                Row(
                    operation=operation.name,
                    routes=sorted({f"{route.method} {route.path}" for route in operation.routes}),
                    request_spec=codec.spec_of(operation.example()) is not None,
                    sdks=sorted({one.sdk for one in here if one.sdk}),
                    targets=sorted({one.target for one in here if one.target}),
                )
            )
        if not rows:
            raise CoverageError(f"{codec.name} is registered and has no operation: no row for it")
        protocols.append(
            Protocol(name=codec.name, pinned_samples=pinned[codec.name], operations=rows)
        )
    return Table(version=__version__, observed=bool(seen), protocols=protocols)


def _sample_files(folder: Traversable) -> Iterator[Traversable]:
    for entry in folder.iterdir():
        samples = entry.joinpath("samples")
        if entry.is_dir() and samples.is_dir():
            yield from (file for file in samples.iterdir() if file.name.endswith(".json"))


@cache
def pinned_samples() -> Counter[str]:
    """How many samples the package ships that are marked pinned, by protocol."""
    count: Counter[str] = Counter()
    for file in _sample_files(files("stuntllm.protocols")):
        document = json.loads(file.read_text(encoding="utf-8"))
        if document["source"]["pinned"]:
            count[document["protocol"]] += len(document["samples"])
    return count


def read_observations(path: Path) -> list[Observation]:
    """The observations a file holds, or every JSON file of a folder."""
    if path.is_dir():
        return [one for file in sorted(path.glob("*.json")) for one in read_observations(file)]
    try:
        return Observations.model_validate_json(path.read_text(encoding="utf-8")).observations
    except (OSError, ValueError, ValidationError) as error:
        raise CoverageError(f"{path}: {error}") from None


def read(path: Path) -> Table:
    """A table from its file."""
    try:
        return Table.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as error:
        raise CoverageError(f"{path}: {error}") from None


def save(document: Table | Observations, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document.model_dump_json(indent=1) + "\n", encoding="utf-8")
