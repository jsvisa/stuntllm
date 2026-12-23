"""The private samples: a directory laid over the package's own.

The directory here is synthetic: the package's samples, marked as if they had been recorded.
No recording enters this repository.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from stuntllm import coverage
from stuntllm.probes import corpus

PACKAGE = Path(corpus.__file__).parent.parent
ROOT = PACKAGE.parent
CHAT = PACKAGE / "protocols" / "openai_chat"
RECORDED = {
    "date": "2026-12-23",
    "model": "synthetic",
    "sdk": "none",
    "probe_set": "1",
    "sanitizer": "1",
}
SOURCE = {"kind": "recording", "pinned": True, "recorded": RECORDED}


def pinned_copy(directory: Path) -> Path:
    """Every shipped sample file, marked as a recording."""
    for file in PACKAGE.glob("protocols/*/samples/*.json"):
        document = {**json.loads(file.read_text()), "source": SOURCE}
        (directory / f"{document['protocol']}.json").write_text(json.dumps(document))
    return directory


def write(directory: Path, samples: list[dict[str, Any]], **source: Any) -> None:
    document = {"protocol": "openai_chat", "source": {**SOURCE, **source}, "samples": samples}
    (directory / "chat.json").write_text(json.dumps(document))


def shape_tests(samples: Path, *files: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files],
        cwd=ROOT.parent,
        env={**os.environ, corpus.ENVIRONMENT: str(samples)},
        capture_output=True,
        text=True,
    )


def test_the_shape_tests_pass_on_a_pinned_directory(tmp_path: Path) -> None:
    files = sorted(str(path) for path in PACKAGE.glob("protocols/*/tests/test_samples.py"))
    run = shape_tests(pinned_copy(tmp_path), *files)
    assert run.returncode == 0, run.stdout[-4000:]


def test_the_shape_tests_read_the_pinned_sample_and_not_the_shipped_one(tmp_path: Path) -> None:
    document = corpus.load(CHAT, "chat_completions")
    completion = document["samples"][0]
    completion["response"]["body"]["a_field_only_the_recording_has"] = "x"
    write(tmp_path, [completion])
    run = shape_tests(tmp_path, str(CHAT / "tests" / "test_samples.py"))
    assert run.returncode == 1, run.stdout[-4000:]
    assert "$.a_field_only_the_recording_has is missing" in run.stdout
    assert "1 failed" in run.stdout


def test_a_pinned_sample_replaces_the_one_of_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(corpus.ENVIRONMENT, raising=False)
    shipped = corpus.load(CHAT, "chat_completions")
    write(tmp_path, [{"name": "completion", "recorded_here": True}, {"name": "unknown_name"}])
    laid = corpus.load(CHAT, "chat_completions", tmp_path)
    assert laid["samples"][0]["recorded_here"] is True
    assert corpus.source_of(laid, laid["samples"][0])["pinned"] is True
    assert laid["samples"][1:] == shipped["samples"][1:]
    assert corpus.source_of(laid, laid["samples"][1])["pinned"] is False
    monkeypatch.setenv(corpus.ENVIRONMENT, str(tmp_path))
    assert corpus.load(CHAT, "chat_completions") == laid


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ({"pinned": False, "kind": "documentation"}, 'marked "pinned": true'),
        ({"recorded": None}, "neither documentation nor a pinned recording"),
        ({"recorded": {**RECORDED, "model": ""}}, "source.recorded lacks model"),
    ],
)
def test_a_file_that_does_not_say_what_recorded_it_is_refused(
    tmp_path: Path, source: dict[str, Any], problem: str
) -> None:
    write(tmp_path, [{"name": "completion"}], **source)
    with pytest.raises(corpus.SamplesError, match=re.escape(problem)) as error:
        corpus.private(tmp_path)
    assert str(tmp_path / "chat.json") in str(error.value)


def test_a_name_twice_and_a_file_that_is_no_sample_file_are_refused(tmp_path: Path) -> None:
    write(tmp_path, [{"name": "completion"}, {"name": "completion"}])
    with pytest.raises(corpus.SamplesError, match="already has a sample named 'completion'"):
        corpus.private(tmp_path)
    (tmp_path / "chat.json").write_text("[]")
    with pytest.raises(corpus.SamplesError, match="not a sample file"):
        corpus.private(tmp_path)
    with pytest.raises(corpus.SamplesError, match="are a directory"):
        corpus.given(tmp_path / "nowhere")


def test_the_coverage_table_counts_a_private_directory_and_holds_nothing_of_it(
    tmp_path: Path,
) -> None:
    write(tmp_path, [{"name": "completion", "request": {"model": "a-private-name"}}])
    table = coverage.build(samples=tmp_path)
    assert table.summary()["pinned_samples"] == 1
    assert "a-private-name" not in table.model_dump_json()
    assert coverage.build().summary()["pinned_samples"] == 0
