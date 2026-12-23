"""The report of the nightly spec diff, as the site reads it.

`tools/spec_drift.py` compares the vendors' machine-readable specs with `stuntllm.specs`,
the samples and the streams, and writes what differs in this format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from stuntllm.core import models
from stuntllm.results.model import ResultsError, problem


class _Model(BaseModel):
    model_config = models.STRICT


class Finding(_Model):
    """One difference. `known` says why it is accepted, and is None for a new one."""

    vendor: str
    kind: str
    operation: str
    name: str
    detail: str = ""
    known: str | None = None


class Report(_Model):
    """One run of the diff."""

    format: Literal[1] = 1
    checked_at: AwareDatetime
    revisions: dict[str, str]
    """What each vendor's spec was: a version and a digest, or a package's version."""
    findings: list[Finding] = Field(default_factory=list)
    stale: list[dict[str, str]] = Field(default_factory=list)
    """Entries of the known list that no finding matched."""


def read(path: Path) -> Report:
    try:
        return Report.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise ResultsError(str(path), problem(error)) from None
    except OSError as error:
        raise ResultsError(str(path), f"could not be read: {error.strerror or error}") from None
