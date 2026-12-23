"""One test run as a file: what was tested, and how every case came out.

Whoever runs the cases writes a run: `pytest_plugin` for a pytest run, the mock's own suite
included, and a test harness for a gateway. `site` builds the pages from any number of runs,
and publishes the runs it kept as one bundle, so that the next build finds their history there.

    {
      "format": 1,
      "id": "stuntllm-0.1.0-20261211T060609Z",
      "started_at": "2026-12-11T06:06:09.412000Z",
      "finished_at": "2026-12-11T06:06:51.020000Z",
      "target": {"name": "stuntllm", "version": "0.1.0", "about": "the mock's own tests"},
      "mock": {
        "version": "0.1.0",
        "commit": "c63f201a2809d9ae5b711143f152f8e9ea585bff",
        "repository": "https://github.com/jsvisa/stuntllm"
      },
      "environment": {"python": "3.11.16", "system": "macOS-26.2-arm64-arm-64-bit"},
      "cases": [
        {
          "id": "src/stuntllm/tests/test_config.py::test_the_default_options",
          "group": "stuntllm",
          "kind": "config",
          "name": "test_the_default_options",
          "outcome": "passed",
          "duration": 0.001
        }
      ]
    }

The keys are fixed on purpose, and a key the format does not know is refused by name, so that
a misspelt one cannot drop a value on its way to a page. What is kept out of a file matters as
much, because the site publishes it: no credential, no host name, no home directory. A
failure's text is kept as pytest wrote it, with the home directory written as `~`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from stuntllm.core import models

FORMAT: Literal[1] = 1
"""The number every file carries as `format`. A file of another number is not read."""

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
"""An id is also the name of a page on the site: letters, digits, a dot, a dash, an underscore."""


def _address(value: str) -> str:
    """An address as a page may link to it: over HTTP or HTTPS, with no credential in it."""
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or parsed.hostname is None:
        raise ValueError("expected an address over http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("an address in a published file carries no credential")
    return value


Link = Annotated[str, AfterValidator(_address)]
"""An address over HTTP or HTTPS. Anything before the `@` of an address, where a credential
would be, makes it refused."""

OWN_ABOUT = "the mock's own test suite"
"""What the site says of a target that is the mock itself."""


class Outcome(StrEnum):
    """How a case came out.

    `failed` is a case whose check did not hold. `errored` is one that could not reach its
    check, as a test whose fixture raised. `skipped` is one the suite chose not to run.
    `unsupported` is one the target has no way to run, as a protocol it does not speak: the
    difference matters on a page, where a skip is a choice and a missing protocol is a fact
    about the target. `looser` is a case of a provider check whose request the vendor
    refuses and the target took: not a failure, and a difference its user should see.
    `not_run` is one the session never got to the end of, as after an interrupt or where the
    runner stopped at a failure: a fact about the run. It is written down, and not left out,
    so that no page reads a run that stopped as a suite that is smaller than it is.
    """

    PASSED = "passed"
    FAILED = "failed"
    ERRORED = "errored"
    SKIPPED = "skipped"
    UNSUPPORTED = "unsupported"
    LOOSER = "looser"
    NOT_RUN = "not_run"


class ResultsError(Exception):
    """A results file that could not be used.

    `path` is the file and `problem` what is wrong with it. A problem with one key names that
    key.
    """

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path}: {problem}")
        self.path = path
        self.problem = problem


class _Model(BaseModel):
    model_config = models.STRICT


class Target(_Model):
    """What a run tested: a gateway, a client or a check at one version, or the mock itself.

    A column of the site is a target at a version, and the latest run of it is what the column
    shows. `about` is one line on what the target is, printed under the column's name.
    """

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    about: str = ""

    @property
    def key(self) -> str:
        """The target as the site names a column of it: `name@version`."""
        return f"{self.name}@{self.version}"


class Mock(_Model):
    """The mock that answered the cases, in the version that answered them.

    `commit` and `repository` are what makes a run reproducible: with both, the site links each
    case to the test that ran it, at the commit it ran at.
    """

    version: str = Field(min_length=1)
    commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{7,40}$")
    repository: Link | None = None


class Case(_Model):
    """One case of a run.

    `id` is what tells a case from another one between runs, a test's nodeid in pytest, and it
    is unique in its run. `group` is what the case is about, a protocol or an area of the
    package, and the site gives each group a page. `kind` is the kind of test it is, as its
    suite names it. `name` and `title` are for reading: the test's own name, and a line in
    words when it has one. `message` says in one line why a case did not pass, and `detail`
    holds the rest, as a traceback or an expected and an actual answer. `path` and `line` are
    where the test is written, from the root of the repository.
    """

    id: str = Field(min_length=1)
    group: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    name: str = Field(min_length=1)
    outcome: Outcome
    duration: float = Field(ge=0)
    title: str | None = None
    message: str | None = None
    detail: JsonValue = None
    path: str | None = None
    line: int | None = Field(default=None, ge=1)

    @property
    def label(self) -> str:
        """The test as the site names it: its file and line when it has them, else its id."""
        if self.path is None:
            return self.id
        return f"{self.path}:{self.line}" if self.line is not None else self.path


class Run(_Model):
    """One run of a suite against one target: a file.

    `complete` is false when the run is not known to say how every case of the suite came
    out. A case the session never got to the end of is written as `not_run`, and a run that
    holds one is incomplete: it is refused as complete, so that no page reads a run that
    stopped as one that ran whole. A run is incomplete too when its session ended as it does
    when a run is interrupted or a file fails to import. The cases in the run are then not all
    the cases, which a page has to say. `exit_status` is what the runner exited with, pytest's
    exit code when the run came from pytest. `environment` says what the cases ran on.
    `run_url` is where the run was made, when it has a page of its own.
    """

    format: Literal[1] = FORMAT
    id: str = Field(pattern=ID_PATTERN)
    started_at: AwareDatetime
    finished_at: AwareDatetime
    target: Target
    mock: Mock
    complete: bool = True
    exit_status: int = 0
    environment: dict[str, str] = Field(default_factory=dict)
    run_url: Link | None = None
    cases: list[Case] = Field(default_factory=list)

    @field_validator("started_at", "finished_at")
    @classmethod
    def _in_utc(cls, at: datetime) -> datetime:
        """Every time is kept in UTC, whatever zone it was written in."""
        return at.astimezone(UTC)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at is before started_at")
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"two cases share the id {case.id!r}")
            if self.complete and case.outcome is Outcome.NOT_RUN:
                raise ValueError("a run that holds a case that did not run is not complete")
            seen.add(case.id)
        return self

    @property
    def duration(self) -> float:
        """How long the run took, in seconds."""
        return (self.finished_at - self.started_at).total_seconds()


class Bundle(_Model):
    """The runs a site kept, published beside its pages for the next build to find."""

    format: Literal[1] = FORMAT
    runs: list[Run] = Field(default_factory=list)


def save(run: Run, path: Path) -> None:
    """Write one run to a file."""
    _write(path, run.model_dump(mode="json"))


def save_bundle(runs: Iterable[Run], path: Path) -> None:
    """Write runs as the site's bundle: every run in full, in the order given."""
    _write(path, Bundle(runs=list(runs)).model_dump(mode="json"))


def read(path: Path) -> list[Run]:
    """The runs a path holds.

    A file is one run, or a bundle of runs. A directory is every JSON file in it, by name.
    Anything else, a file that cannot be read or is not one of the two, raises
    `ResultsError`.
    """
    if path.is_dir():
        found: list[Run] = []
        for file in sorted(path.glob("*.json")):
            found.extend(read(file))
        return found
    name = str(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ResultsError(name, f"could not be read: {error.strerror or error}") from None
    except ValueError as error:
        raise ResultsError(name, f"not valid JSON: {error}") from None
    if not isinstance(document, dict) or not {"cases", "runs"} & document.keys():
        raise ResultsError(name, "neither a run nor a bundle of runs")
    kind = Bundle if "runs" in document else Run
    try:
        held = kind.model_validate(document)
    except ValidationError as error:
        raise ResultsError(name, problem(error)) from None
    return held.runs if isinstance(held, Bundle) else [held]


def merge(runs: Iterable[Run]) -> list[Run]:
    """The runs in the order given, each id once.

    A run whose file reaches the list twice, as a directory and a file in it both do, is one
    run when the two agree. Two runs of one id that differ is an error: one of them is not the
    run its id says it is.
    """
    merged: dict[str, Run] = {}
    for run in runs:
        held = merged.get(run.id)
        if held is None:
            merged[run.id] = run
        elif held != run:
            raise ResultsError(run.id, "two different runs share this id")
    return list(merged.values())


def problem(error: ValidationError) -> str:
    """What is wrong with a document, in one line: each problem, in the key it is in."""
    told: list[str] = []
    for one in error.errors():
        key = ".".join(str(part) for part in one["loc"])
        if one["type"] == "extra_forbidden":
            told.append(f"unknown key {key!r}")
        else:
            told.append(f"{key}: {one['msg']}" if key else one["msg"])
    return "; ".join(told)


def _write(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
