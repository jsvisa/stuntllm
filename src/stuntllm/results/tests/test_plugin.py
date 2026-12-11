"""pytest_plugin: a run of a suite as a file, made the way a test harness runs pytest."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from stuntllm import __version__
from stuntllm.results import model
from stuntllm.results import pytest_plugin as plugin
from stuntllm.results.tests import samples

PLUGIN = "stuntllm.results.pytest_plugin"
"""How the plugin is named to pytest, and to nothing else."""

OUT = "out"
"""The folder a suite's run is written to, beside the suite."""

PASSED = model.Outcome.PASSED
FAILED = model.Outcome.FAILED
ERRORED = model.Outcome.ERRORED
SKIPPED = model.Outcome.SKIPPED
NOT_RUN = model.Outcome.NOT_RUN

SUITE = '''\
"""Every way a test can come out."""

from pathlib import Path

import pytest


def test_passes():
    """The first paragraph

    is joined on one line.
    """
    assert True


def test_fails():
    assert 1 == 2, "one is not two"


@pytest.mark.skip(reason="no credential for this one")
def test_skipped():
    pass


@pytest.fixture
def broken():
    raise RuntimeError("the fixture broke")


def test_errors(broken):
    pass


@pytest.mark.xfail(reason="known to fail")
def test_xfails():
    assert False


@pytest.mark.parametrize("kind", ["a", "b"])
def test_parametrized(kind):
    assert kind == "a"


def test_tells_where_it_ran():
    assert str(Path.home()) == "nowhere"
'''
"""A suite with a case for each way a test comes out in a run that is whole, short of
`unsupported`, which a target makes and not a test."""


def write(folder: Path, **files: str) -> Path:
    """A suite of a file per entry, in a folder of its own."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder


def environment(**given: str) -> dict[str, str]:
    """This process's environment as a test harness gets it: with nothing left of the workflow
    the outer run may be in, and with what a test gives."""
    kept = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GITHUB_", "PYTEST_", "GIT_"))
    }
    return {**kept, **given}


def ran(
    suite: Path, *options: str, env: Mapping[str, str] | None = None, asked: bool = True
) -> subprocess.CompletedProcess[str]:
    """A pytest run of a suite with the plugin, as a process: the way a harness runs it."""
    results = [f"--stuntllm-results={suite.parent / OUT}"] if asked else []
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            ".",
            "-p",
            PLUGIN,
            *results,
            "-p",
            "no:cacheprovider",
            "-q",
            *options,
        ],
        cwd=suite,
        env=environment(**(env or {})),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def the_run(suite: Path) -> model.Run:
    """The one run a suite's folder holds."""
    runs = model.read(suite.parent / OUT)
    assert len(runs) == 1
    return runs[0]


def named(run: model.Run, name: str) -> model.Case:
    """The case of a run by the test's own name."""
    return next(case for case in run.cases if case.name == name)


def git(folder: Path, *arguments: str) -> str:
    """A git command in a folder, with nothing of this machine's git configuration in its way."""
    done = subprocess.run(
        [
            "git",
            "-C",
            str(folder),
            "-c",
            "commit.gpgsign=false",
            "-c",
            f"core.hooksPath={folder / 'no-hooks'}",
            "-c",
            "user.name=a test",
            "-c",
            "user.email=a-test@example.invalid",
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return done.stdout


def line_of(name: str, text: str = SUITE) -> int:
    """The line a test of a suite is written on, by its own name and however it takes arguments."""
    return next(
        number
        for number, line in enumerate(text.splitlines(), start=1)
        if line.startswith(f"def {name}(")
    )


def test_every_way_a_test_comes_out_is_a_case(tmp_path: Path) -> None:
    """A case is written for each test, with how it came out and why, whatever the run came to."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    done = ran(suite)
    assert done.returncode == 1
    assert f"stuntllm results: wrote {tmp_path / OUT}" in done.stdout
    run = the_run(suite)
    assert (run.complete, run.exit_status) == (True, 1)
    came_out = {case.name: case.outcome for case in run.cases}
    assert came_out == {
        "test_passes": PASSED,
        "test_fails": FAILED,
        "test_skipped": SKIPPED,
        "test_errors": ERRORED,
        "test_xfails": SKIPPED,
        "test_parametrized[a]": PASSED,
        "test_parametrized[b]": FAILED,
        "test_tells_where_it_ran": FAILED,
    }
    assert run.cases == sorted(run.cases, key=lambda case: line_of(case.name.rstrip("[ab]")))
    assert all(case.duration >= 0 for case in run.cases)


def test_a_case_says_why_it_came_out_as_it_did(tmp_path: Path) -> None:
    """The message is the line a reader looks for; the text under it is all that pytest told."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    run = the_run(suite)
    failed = named(run, "test_fails")
    assert failed.message == "AssertionError: one is not two"
    assert 'assert 1 == 2, "one is not two"' in str(failed.detail)
    assert "E       AssertionError: one is not two" in str(failed.detail)
    assert named(run, "test_errors").message == "RuntimeError: the fixture broke"
    assert named(run, "test_parametrized[b]").detail is not None
    assert named(run, "test_passes").message is None
    assert named(run, "test_passes").detail is None


def test_a_skip_and_an_expected_failure_say_why(tmp_path: Path) -> None:
    """A skip is a choice, and the page says which: the marker's reason, as pytest tells it."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    run = the_run(suite)
    assert named(run, "test_skipped").message == "no credential for this one"
    assert named(run, "test_xfails").message == "xfail: known to fail"


def test_a_case_is_placed_by_the_layout_of_the_suite(tmp_path: Path) -> None:
    """A case of a suite of the mock's own layout is in the group of its protocol and the kind
    of its file. Any other suite is grouped by its folder."""
    suite = write(
        tmp_path / "suite",
        **{
            "test_ways.py": SUITE,
            "conformance/test_stream.py": "def test_streams():\n    assert True\n",
        },
    )
    ran(suite)
    run = the_run(suite)
    case = named(run, "test_fails")
    assert (case.group, case.kind) == ("ways", "ways")
    assert (case.path, case.line) == ("test_ways.py", line_of("test_fails"))
    stream = named(run, "test_streams")
    assert (stream.group, stream.kind, stream.path) == (
        "conformance",
        "stream",
        "conformance/test_stream.py",
    )


def test_a_docstring_is_the_title_of_a_case(tmp_path: Path) -> None:
    """The first paragraph of a test's docstring, on one line: none when it has none."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    run = the_run(suite)
    assert named(run, "test_passes").title == "The first paragraph"
    assert named(run, "test_fails").title is None


def test_a_parametrized_test_is_a_case_per_parameter(tmp_path: Path) -> None:
    """A case per parameter, each where pytest says the test is written: at the line its
    definition starts on, the decorator's."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    run = the_run(suite)
    first = named(run, "test_parametrized[a]")
    assert first.id == "test_ways.py::test_parametrized[a]"
    decorator = next(n for n, line in enumerate(SUITE.splitlines(), 1) if "parametrize" in line)
    assert (first.path, first.line) == ("test_ways.py", decorator)
    assert named(run, "test_parametrized[b]").line == decorator


def test_the_home_directory_is_not_written(tmp_path: Path) -> None:
    """The file is published. Whose machine the tests ran on is not in it: the home directory
    is written as `~` wherever it appears."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    [file] = (tmp_path / OUT).iterdir()
    text = file.read_text(encoding="utf-8")
    assert str(Path.home()) not in text
    assert "AssertionError: assert '" in named(the_run(suite), "test_tells_where_it_ran").message


def test_the_target_is_the_mock_unless_one_is_named(tmp_path: Path) -> None:
    """A run of the mock's own tests tests the mock. A harness names what it tests, and the run
    is filed under that name and version."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    run = the_run(suite)
    assert run.target == model.Target(name="stuntllm", version=__version__, about=model.OWN_ABOUT)
    assert run.id.startswith(f"stuntllm-{__version__}-")
    assert run.mock.version == __version__
    assert (run.mock.commit, run.mock.repository, run.run_url) == (None, None, None)
    assert run.environment == {"python": platform.python_version(), "system": platform.platform()}

    ran(
        suite,
        "--stuntllm-target",
        "litellm@1.77.4",
        "--stuntllm-target-about",
        "the LiteLLM proxy",
    )
    gateway = next(run for run in model.read(tmp_path / OUT) if run.target.name == "litellm")
    assert gateway.target == model.Target(
        name="litellm", version="1.77.4", about="the LiteLLM proxy"
    )
    assert gateway.id.startswith("litellm-1.77.4-")
    assert gateway.mock.version == __version__


@pytest.mark.parametrize("given", ["litellm", "litellm@", "  "])
def test_a_target_without_a_name_or_a_version_is_a_usage_error(tmp_path: Path, given: str) -> None:
    """A column is named by a version. A target without one has no column, so the run does not
    start, and no file is written."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    done = ran(suite, "--stuntllm-target", given)
    assert done.returncode == 4
    assert "--stuntllm-target" in done.stderr
    assert "NAME@VERSION" in done.stderr
    assert not (tmp_path / OUT).exists()


def test_a_file_that_fails_to_import_is_a_case_of_its_own(tmp_path: Path) -> None:
    """A run is never short of cases without saying so: a file that could not be imported is a
    case of its own, `errored`, before every other. The tests that were collected and never ran,
    as pytest runs none after a collection error, are written down as ones that did not run."""
    suite = write(
        tmp_path / "suite",
        **{"test_unimportable.py": "import does_not_exist\n", "test_importable.py": SUITE},
    )
    done = ran(suite)
    assert done.returncode == 2
    run = the_run(suite)
    assert (run.complete, run.exit_status) == (False, 2)
    assert [(case.id, case.group, case.kind) for case in run.cases[:1]] == [
        ("test_unimportable.py", "collection", "collection")
    ]
    case = run.cases[0]
    assert case.outcome is ERRORED
    assert case.message is not None
    assert case.message.startswith("ImportError while importing")
    assert "ModuleNotFoundError" in str(case.detail)
    assert "does_not_exist" in str(case.detail)
    assert len(run.cases) == 9
    assert all(
        case.outcome is NOT_RUN and case.path == "test_importable.py" for case in run.cases[1:]
    )


LEAVES = "def test_stops():\n    pytest.exit('no more')"
"""A test that ends the session where it stands."""

INTERRUPTS = "def test_stops():\n    raise KeyboardInterrupt()"
"""A test interrupted where it stands, as a Ctrl-C does."""

INTERRUPTS_SETUP = (
    "@pytest.fixture\ndef broken():\n    raise KeyboardInterrupt()\n\n\n"
    "def test_stops(broken):\n    pass"
)
"""A test whose fixture is interrupted before it reaches its check."""

FAILS = "def test_stops():\n    assert 1 == 2"
"""A test that fails, for a runner that stops at a failure."""

STOPPING = """\
import pytest


def test_first():
    pass


{middle}

def test_last():
    pass
"""
"""A suite that stops in its middle: what stops it is written into the gap."""

THREE = ("test_first", "test_stops", "test_last")
"""The tests of `STOPPING`, in the order they run."""


@pytest.mark.parametrize(
    ("middle", "options", "exit_status", "why"),
    [
        (LEAVES, [], 2, "was interrupted before this case ran"),
        (INTERRUPTS, [], 2, "was interrupted before this case ran"),
        (INTERRUPTS_SETUP, [], 2, "was interrupted before this case ran"),
        (FAILS, ["--maxfail=1"], 1, "stopped before this case ran: stopping after 1 failures"),
    ],
    ids=["exit", "interrupt", "interrupt in a fixture", "maxfail"],
)
def test_a_case_the_session_never_finished_is_written_as_not_run(
    tmp_path: Path, middle: str, options: list[str], exit_status: int, why: str
) -> None:
    """However a session stops in the middle, the cases it did not get to the end of are
    written down as `not_run`, with why. None of them is a pass, and the run says it is
    incomplete: its exit status is 1 where a runner stops at a failure, as it is for a run that
    failed and ran to its end."""
    text = STOPPING.format(middle=middle)
    suite = write(tmp_path / "suite", **{"test_stops.py": text})
    done = ran(suite, *options)
    assert done.returncode == exit_status
    run = the_run(suite)
    assert (run.complete, run.exit_status) == (False, exit_status)
    assert {case.name: case.outcome for case in run.cases} == {
        "test_first": PASSED,
        "test_stops": FAILED if options else NOT_RUN,
        "test_last": NOT_RUN,
    }
    left = [case for case in run.cases if case.outcome is NOT_RUN]
    assert len(left) == (1 if options else 2)
    for case in left:
        assert f"the session {why}" in case.message
        assert case.detail is None
    lines = [line_of(name, text) for name in THREE]
    assert [(case.path, case.line) for case in run.cases] == [
        ("test_stops.py", line) for line in lines
    ]
    assert all(case.group == "stops" for case in run.cases)


def test_a_run_that_fails_and_ran_to_its_end_is_complete(tmp_path: Path) -> None:
    """A run is complete when each of its cases came to an outcome, however red: its exit
    status is 1, and no case is one that did not run."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(suite)
    run = the_run(suite)
    assert (run.complete, run.exit_status) == (True, 1)
    assert all(case.outcome is not NOT_RUN for case in run.cases)


def test_the_plugin_does_nothing_until_a_file_is_asked_for(tmp_path: Path) -> None:
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    done = ran(suite, asked=False)
    assert done.returncode == 1
    assert not (tmp_path / OUT).exists()
    assert "stuntllm results" not in done.stdout + done.stderr


def test_the_plugin_is_not_loaded_through_an_entry_point() -> None:
    """The mock's own plugin is loaded at the start of every run. This one is named with `-p`,
    so that a downstream run is left as it was."""
    loaded = [point.value for point in entry_points(group="pytest11")]
    assert "stuntllm.pytest_plugin" in loaded
    assert PLUGIN not in loaded


def test_the_options_are_listed_under_their_own_group(tmp_path: Path) -> None:
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    done = ran(suite, "--help")
    assert done.returncode == 0
    assert "the run as a file, for the results site:" in done.stdout
    for option in ("--stuntllm-results", "--stuntllm-target", "--stuntllm-target-about"):
        assert option in done.stdout
    assert not (tmp_path / OUT).exists()


def test_a_workflow_says_where_its_run_was_made(tmp_path: Path) -> None:
    """In a workflow, the run is told of the workflow's own variables: the commit, the
    repository, and the page of the run itself."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    ran(
        suite,
        env={
            "GITHUB_SHA": samples.COMMIT,
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "example/stuntllm",
            "GITHUB_RUN_ID": "123",
        },
    )
    run = the_run(suite)
    assert run.mock == model.Mock(
        version=__version__, commit=samples.COMMIT, repository=samples.REPOSITORY
    )
    assert run.run_url == samples.RUN_URL


def test_in_a_checkout_the_run_says_its_commit_and_its_remote(tmp_path: Path) -> None:
    """Outside a workflow, the commit is asked of the checkout, and the repository of `origin`."""
    suite = write(tmp_path / "suite", **{"test_ways.py": SUITE})
    git(suite, "init", "-q")
    git(suite, "remote", "add", "origin", "git@github.com:example/stuntllm.git")
    git(suite, "commit", "-q", "--allow-empty", "-m", "a commit")
    ran(suite)
    run = the_run(suite)
    assert run.mock.commit == git(suite, "rev-parse", "HEAD").strip()
    assert run.mock.repository == samples.REPOSITORY
    assert run.run_url is None


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        ("src/stuntllm/protocols/gemini/tests/test_conformance.py", ("gemini", "conformance")),
        ("src/stuntllm/protocols/tests/test_registry.py", ("protocols", "registry")),
        ("src/stuntllm/core/tests/test_recorder.py", ("core", "recorder")),
        ("src/stuntllm/tests/test_cli.py", ("stuntllm", "cli")),
        ("tests/gateway/test_messages.py", ("tests/gateway", "messages")),
        ("test_smoke.py", ("smoke", "smoke")),
    ],
)
def test_a_test_is_placed_in_a_group_and_a_kind_by_its_file(
    file: str, expected: tuple[str, str]
) -> None:
    assert plugin.place(file) == expected


@pytest.mark.parametrize(
    ("remote", "expected"),
    [
        ("git@github.com:example/stuntllm.git", "https://github.com/example/stuntllm"),
        ("ssh://git@github.com/example/stuntllm.git", "https://github.com/example/stuntllm"),
        ("https://github.com/example/stuntllm.git", "https://github.com/example/stuntllm"),
        ("https://user:token@github.com/example/stuntllm", "https://github.com/example/stuntllm"),
        ("/srv/git/stuntllm.git", None),
        ("file:///srv/git/stuntllm.git", None),
        ("", None),
    ],
)
def test_the_address_of_a_repository_is_read_from_a_remote(
    remote: str, expected: str | None
) -> None:
    """The two common forms of a remote, and nothing before the `@`: a credential is not
    published. Anything else is no address."""
    assert plugin.address(remote) == expected


def test_an_id_is_the_target_and_the_minute_it_started() -> None:
    at = datetime(2026, 12, 11, 6, 6, 9, tzinfo=UTC)
    assert plugin.run_id("litellm", "1.77.4", at) == "litellm-1.77.4-20261211T060609Z"
    assert plugin.run_id("some gateway", "v2 beta", at) == "some-gateway-v2-beta-20261211T060609Z"
    with pytest.raises(ValueError, match="not a name a file can have"):
        plugin.run_id("-leading", "1", at)


def test_a_failure_text_is_cut_and_says_so() -> None:
    assert plugin.cut("short") == "short"
    cut = plugin.cut("x" * (plugin.MAX_DETAIL + 10))
    assert cut.startswith("x" * plugin.MAX_DETAIL)
    assert cut.endswith("10 more characters")


def test_the_home_directory_is_written_as_a_tilde() -> None:
    home = str(Path.home())
    assert plugin.scrub(f"read {home}/a and {home}") == "read ~/a and ~"
