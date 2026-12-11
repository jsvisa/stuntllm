"""model: a run as a file, and what is refused on its way in or out."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from stuntllm.results import model
from stuntllm.results.tests import samples

PASSED = model.Outcome.PASSED
FAILED = model.Outcome.FAILED


def refused(document: object, tmp_path: Path) -> str:
    """The problem a document is refused with, when it is read from a file."""
    file = tmp_path / "run.json"
    file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(model.ResultsError) as raised:
        model.read(file)
    assert raised.value.path == str(file)
    return raised.value.problem


def document(run: model.Run, **changes: object) -> dict[str, object]:
    """A run as it is written to a file, with what a test changes in it."""
    return {**run.model_dump(mode="json"), **changes}


def test_a_run_is_one_line_of_json_and_reads_back_as_it_was(tmp_path: Path) -> None:
    """What goes in is what comes out: a page shows a run as it was written."""
    run = samples.a_run(
        cases=[
            samples.a_case(),
            samples.a_case(
                f"{samples.GEMINI}::test_two",
                outcome=FAILED,
                message="assert 200 == 400",
                detail={"expected": 400, "got": 200},
            ),
        ]
    )
    file = tmp_path / "runs" / f"{run.id}.json"
    model.save(run, file)
    assert model.read(file) == [run]
    text = file.read_text(encoding="utf-8")
    assert "\n" not in text
    assert json.loads(text)["cases"][1]["detail"] == {"expected": 400, "got": 200}


def test_every_time_is_kept_in_utc() -> None:
    """A page reads `2026-12-11 06:06 UTC` and not the zone of the machine that ran the tests."""
    morning = datetime(2026, 12, 11, 14, 6, 9, tzinfo=timezone(timedelta(hours=8)))
    run = samples.a_run(started_at=morning, finished_at=morning + timedelta(seconds=42))
    assert run.started_at == datetime(2026, 12, 11, 6, 6, 9, tzinfo=UTC)
    assert run.started_at.tzinfo is UTC


def test_a_key_the_format_does_not_know_is_refused_by_name(tmp_path: Path) -> None:
    """A misspelt key is an error, and not a value dropped on its way to a page."""
    misspelt = document(samples.a_run())
    misspelt["targe"] = misspelt.pop("target")
    assert "unknown key 'targe'" in refused(misspelt, tmp_path)


def test_a_key_a_case_does_not_know_is_refused_where_it_is(tmp_path: Path) -> None:
    misspelt = document(samples.a_run())
    misspelt["cases"][0]["titel"] = "The first paragraph"
    assert "unknown key 'cases.0.titel'" in refused(misspelt, tmp_path)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"format": 2}, "format"),
        ({"id": "a/b"}, "id"),
        ({"started_at": "2026-12-11T06:06:09"}, "started_at"),
        ({"finished_at": "2026-12-11T06:06:08Z"}, "finished_at is before started_at"),
        ({"exit_status": "one"}, "exit_status"),
        ({"cases": "none"}, "cases"),
        ({"mock": {"version": "0.1.0", "commit": "main"}}, "mock.commit"),
        (
            {"mock": {"version": "0.1.0", "repository": "ftp://example.com/stuntllm"}},
            "mock.repository",
        ),
        (
            {"mock": {"version": "0.1.0", "repository": "https://user:token@example.com/s/r"}},
            "credential",
        ),
        ({"run_url": "/actions/runs/123"}, "run_url"),
    ],
)
def test_what_a_run_cannot_hold_is_refused(
    tmp_path: Path, change: dict[str, object], problem: str
) -> None:
    """Each problem names the key it is in."""
    told = refused(document(samples.a_run(), **change), tmp_path)
    assert problem in told


def test_two_cases_of_one_id_are_refused(tmp_path: Path) -> None:
    """A case is told from another by its id between runs: two of one id is not a run."""
    twice = [samples.a_case().model_dump(mode="json")] * 2
    told = refused(document(samples.a_run(), cases=twice), tmp_path)
    assert "two cases share the id" in told


def test_a_run_that_holds_a_case_that_did_not_run_cannot_be_complete(tmp_path: Path) -> None:
    """A page reads `complete` as a promise that every case came out. A run that holds a case
    which did not run breaks it, so the promise is refused as the file is read."""
    left = samples.a_case(
        f"{samples.GEMINI}::test_left",
        outcome=samples.NOT_RUN,
        message=samples.INTERRUPTED,
    ).model_dump(mode="json")
    told = refused(
        document(samples.a_run(), cases=[samples.a_case().model_dump(mode="json"), left]), tmp_path
    )
    assert "a run that holds a case that did not run is not complete" in told


@pytest.mark.parametrize("case_id", ["", "with a space", "-starts-with-a-dash", "../up", "a/b"])
def test_an_id_is_a_name_a_file_can_have(tmp_path: Path, case_id: str) -> None:
    """A run's id is the name of its page: what a file can be called, and nothing else."""
    told = refused(document(samples.a_run(), id=case_id), tmp_path)
    assert told.startswith("id: String should match pattern"), told


def test_an_outcome_the_format_does_not_know_is_refused(tmp_path: Path) -> None:
    misspelt = document(samples.a_run())
    misspelt["cases"][0]["outcome"] = "error"
    assert "cases.0.outcome" in refused(misspelt, tmp_path)


def test_a_commit_is_a_hash_as_git_names_one(tmp_path: Path) -> None:
    """A commit goes into the address of a link: nothing else can stand in its place."""
    short = samples.a_run(mock=model.Mock(version="0.1.0", commit="c63f201"))
    assert model.Run(**document(short)) == short
    assert "mock.commit" in refused(document(samples.a_run(), mock={"commit": "HEAD~2"}), tmp_path)


def test_a_bundle_holds_many_runs_and_reads_as_them(tmp_path: Path) -> None:
    runs = [samples.a_run(), samples.a_run("stuntllm-0.1.0-20261212T060609Z")]
    file = tmp_path / "runs.json"
    model.save_bundle(runs, file)
    assert model.read(file) == runs
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "format": 1,
        "runs": [run.model_dump(mode="json") for run in runs],
    }


def test_a_folder_is_read_as_its_files_by_name(tmp_path: Path) -> None:
    """A run the folder holds once in its own file and once in a bundle is still one run."""
    first, third = (samples.a_run(f"stuntllm-0.1.0-2026121{day}T060609Z") for day in "13")
    second = samples.a_run("stuntllm-0.1.0-20261212T060609Z")
    folder = samples.written([third, first], tmp_path / "runs")
    model.save_bundle([second], folder / "between.json")
    assert model.read(folder) == [second, first, third]
    again = model.read(folder / f"{third.id}.json")
    assert model.merge([*model.read(folder), *again]) == [second, first, third]


def test_an_empty_folder_holds_no_run(tmp_path: Path) -> None:
    assert model.read(tmp_path) == []


def test_a_file_that_cannot_be_read_is_an_error_that_names_it(tmp_path: Path) -> None:
    """Nothing is passed over in silence: a file is a run, or the build stops and says why."""
    missing = tmp_path / "missing.json"
    with pytest.raises(model.ResultsError, match="could not be read") as raised:
        model.read(missing)
    assert raised.value.path == str(missing)

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(model.ResultsError, match="not valid JSON") as raised:
        model.read(broken)
    assert raised.value.path == str(broken)

    for told in ("[]", "{}", '{"format": 1}'):
        neither = tmp_path / "neither.json"
        neither.write_text(told, encoding="utf-8")
        with pytest.raises(model.ResultsError, match="neither a run nor a bundle of runs"):
            model.read(neither)


def test_the_same_run_twice_is_one_run_and_two_of_one_id_that_differ_is_an_error() -> None:
    """Two runs of one id that differ: one of them is not the run its id says it is."""
    run = samples.a_run()
    assert model.merge([run, run]) == [run]
    with pytest.raises(model.ResultsError, match="two different runs share this id") as raised:
        model.merge([run, samples.a_run(exit_status=1)])
    assert raised.value.path == run.id


def test_a_case_is_named_by_its_test_and_by_where_it_is_written() -> None:
    """With a line, without one, and with neither: the id is what is left."""
    written = samples.a_case()
    assert written.label == f"{samples.GEMINI}:12"
    assert samples.a_case(line=None).label == samples.GEMINI
    unknown = samples.a_case(path=None, line=None)
    assert unknown.label == unknown.id
