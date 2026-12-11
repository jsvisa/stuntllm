"""__main__: the command that builds the site, as a workflow runs it and as a function."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from stuntllm.results import __main__, model, site
from stuntllm.results.tests import samples

SAID = "3 targets, 2 groups, 6 pages, 3 runs kept"


def ran(*arguments: str) -> subprocess.CompletedProcess[str]:
    """The command as a process, the way a workflow runs it."""
    return subprocess.run(
        [sys.executable, "-m", "stuntllm.results", *arguments],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_the_command_builds_the_site_and_says_what_it_made_and_where_it_is(tmp_path: Path) -> None:
    """What it prints on the way out is a log a person can read: what was made, and where."""
    runs = samples.written(samples.cast(), tmp_path / "runs")
    out = tmp_path / "site"
    done = ran("site", str(runs), "--out", str(out))
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"stuntllm results: {SAID}; the site is in {out}\n"
    assert done.stderr == ""
    assert sorted(path.name for path in out.iterdir()) == [
        "data",
        "groups",
        "index.html",
        "runs",
        "style.css",
    ]


def test_a_run_a_bundle_and_a_folder_are_each_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command is given runs in any of the three shapes a site finds them in: one run, the
    bundle a site published, and a folder of either."""
    first, second, third = samples.history(3)
    file = tmp_path / f"{third.id}.json"
    model.save(third, file)
    folder = samples.written([first], tmp_path / "runs")
    site.build([second], tmp_path / "earlier")
    bundle = tmp_path / "earlier" / "data" / "runs.json"
    assert (
        __main__.main(["site", str(file), str(folder), str(bundle), "--out", str(tmp_path / "s")])
        == 0
    )
    assert model.read(tmp_path / "s" / "data" / "runs.json") == [third, second, first]
    assert capsys.readouterr().out.startswith(
        "stuntllm results: 1 target, 2 groups, 6 pages, 3 runs kept"
    )


def test_a_run_that_reaches_the_command_twice_is_one_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder and a file in it both hold a run. It is one run in the site, and not two that
    quarrel over an id."""
    folder = samples.written(samples.cast(), tmp_path / "runs")
    again = folder / f"{samples.NEW}.json"
    out = tmp_path / "site"
    assert __main__.main(["site", str(folder), str(again), "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"stuntllm results: {SAID}; the site is in {out}\n"


def test_a_file_that_cannot_be_read_ends_the_command_with_2_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that is not there is said on stderr, by its path, and nothing is written: a site is
    never published from part of its runs."""
    missing = tmp_path / "nowhere"
    assert __main__.main(["site", str(missing), "--out", str(tmp_path / "site")]) == 2
    told = capsys.readouterr()
    assert told.out == ""
    assert told.err == (
        f"stuntllm results: {missing}: could not be read: No such file or directory\n"
    )
    assert not (tmp_path / "site").exists()


def test_a_file_that_is_not_a_run_is_refused_by_what_is_wrong_with_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that is JSON and not a run says which keys are missing or unknown, so that the one
    who wrote it sees what to fix."""
    file = tmp_path / "run.json"
    file.write_text('{"format": 1, "cases": [], "colour": "green"}', encoding="utf-8")
    assert __main__.main(["site", str(file), "--out", str(tmp_path / "site")]) == 2
    told = capsys.readouterr().err
    assert told.startswith(f"stuntllm results: {file}: ")
    for problem in ("id: Field required", "unknown key 'colour'"):
        assert problem in told
    assert not (tmp_path / "site").exists()


def test_keeping_no_run_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = samples.written(samples.cast(), tmp_path / "runs")
    out = tmp_path / "site"
    assert __main__.main(["site", str(runs), "--out", str(out), "--keep", "0"]) == 2
    assert capsys.readouterr().err == "stuntllm results: keep: expected 1 or more\n"
    assert not out.exists()


def test_a_folder_that_is_not_empty_is_left_as_it_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An earlier site in the folder would be published with the new pages. The command says so
    and writes nothing over it."""
    runs = samples.written(samples.cast(), tmp_path / "runs")
    out = tmp_path / "site"
    out.mkdir()
    (out / "index.html").write_text("an earlier site", encoding="utf-8")
    assert __main__.main(["site", str(runs), "--out", str(out)]) == 2
    assert capsys.readouterr().err == (
        f"stuntllm results: {out}: is not an empty folder: an earlier site is in it\n"
    )
    assert [path.name for path in out.iterdir()] == ["index.html"]


def test_keeping_fewer_runs_is_an_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = samples.written(samples.history(5), tmp_path / "runs")
    out = tmp_path / "site"
    assert __main__.main(["site", str(runs), "--out", str(out), "--keep", "3"]) == 0
    assert capsys.readouterr().out == (
        "stuntllm results: 1 target, 2 groups, 6 pages, 3 runs kept, "
        f"2 runs left out as the oldest; the site is in {out}\n"
    )


def test_the_command_without_what_it_needs_says_how_to_use_it() -> None:
    """No subcommand, no run or no folder to write to: how to use the command is said, and the
    status is 2, as it is for a run that cannot be read."""
    for arguments in ((), ("site", "runs"), ("site", "--out", "site"), ("sites", "runs")):
        done = ran(*arguments)
        assert done.returncode == 2, arguments
        assert "usage: python -m stuntllm.results" in done.stderr, arguments


def test_the_help_says_what_the_command_does() -> None:
    """The command's own help names its subcommand, and the subcommand's help names each of its
    arguments."""
    done = ran("--help")
    assert done.returncode == 0
    for told in ("usage: python -m stuntllm.results", "Build the site", "site"):
        assert told in done.stdout
    done = ran("site", "--help")
    assert done.returncode == 0
    for told in ("RUNS", "--out DIR", "--keep N", "a new folder, or an empty one"):
        assert told in done.stdout
