"""The results of a pytest run as one file, written when the run ends.

The plugin is loaded by name, so that a run which does not ask for it is left as it was:

    uv run pytest -p stuntllm.results.pytest_plugin --stuntllm-results runs/

It writes the run whatever came of the tests: when they pass, when they fail, and when the
session is interrupted. A file that fails to import is a case of its own, `errored`, so a run
is never short of cases without saying so. So is a test the session never got to the end of, as
one after an interrupt or where the runner stopped at a failure: it is `not_run`, and the run
says it is incomplete. The file is there for a page however red the run is.

The target is what was tested. It is the mock by default, at the mock's own version, which is
what a run of the mock's own tests tests. A test harness names what it tests, in a version:

    ... --stuntllm-target litellm@1.77.4 --stuntllm-target-about "the LiteLLM proxy"

Where the run was made is read from a workflow's own variables when there is a workflow,
`GITHUB_SHA` and the rest, and else from the checkout, with git. Nothing else of the environment
is read: the file is published.
"""

from __future__ import annotations

import inspect
import os
import platform
import re
import subprocess
from collections.abc import Generator, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import pytest
from pydantic import ValidationError

from stuntllm import __version__
from stuntllm.results import model

RESULTS = "--stuntllm-results"
"""The option that turns the plugin on: the folder the run is written to."""

TARGET = "--stuntllm-target"
"""The option that names what was tested, as `NAME@VERSION`."""

ABOUT = "--stuntllm-target-about"
"""The option that says in a line what the target is, for the page to print under its name."""

MOCK = "stuntllm"
"""The name of the mock as a target."""

PLUGIN = "stuntllm-results"
"""What the reporter is registered as, with pytest's plugin manager."""

COLLECTION = "collection"
"""The group of a file that failed to import: a case of the run, and of no protocol."""

MAX_DETAIL = 64_000
"""How much of a failure's text is kept. What is beyond is cut, and the text says so."""

MAX_TITLE = 200
"""How much of a test's docstring is kept as its title."""

GIT_TIMEOUT = 10
"""How long git has to answer, in seconds."""

INCOMPLETE = (
    pytest.ExitCode.INTERRUPTED,
    pytest.ExitCode.INTERNAL_ERROR,
    pytest.ExitCode.USAGE_ERROR,
    pytest.ExitCode.NO_TESTS_COLLECTED,
)
"""The exit statuses of a session that ended before it ran every case, or ran none."""


def place(file: str) -> tuple[str, str]:
    """`(group, kind)` of a test, from the path of its file from the root of the checkout.

    The mock's own tests follow one layout: a protocol's tests sit in a `tests/` folder beside
    its codec, and the file they are in is named for the kind of test it holds. So
    `src/stuntllm/protocols/gemini/tests/test_conformance.py` is the group `gemini` and the kind
    `conformance`; `src/stuntllm/core/tests/test_recorder.py` is `core` and `recorder`; the tests
    that every protocol shares, in `src/stuntllm/protocols/tests/`, are the group `protocols`;
    and a test of the package as a whole, in `src/stuntllm/tests/`, is in the group `stuntllm`.

    Any other suite, as a test harness is, is grouped by the folder its file is in, and its kind
    is the file's own name without `test_`.
    """
    parts = PurePosixPath(file).parts or ("",)
    kind = parts[-1].removesuffix(".py").removeprefix("test_") or "test"
    package = ("src", "stuntllm")
    if len(parts) == 6 and parts[:3] == (*package, "protocols") and parts[4] == "tests":
        return parts[3], kind
    if len(parts) == 5 and parts[:2] == package and parts[3] == "tests":
        return parts[2], kind
    if len(parts) == 4 and parts[:2] == package and parts[2] == "tests":
        return MOCK, kind
    folder = PurePosixPath(*parts[:-1]).as_posix()
    return (folder if folder not in ("", ".") else kind), kind


def target(given: str | None) -> tuple[str, str]:
    """`(name, version)` of what was tested: `NAME@VERSION`, or the mock's own when none is
    given. A target given any other way is an error: a version is what a page's column is
    named by, so a target without one has no column."""
    if given is None:
        return MOCK, __version__
    name, _, version = given.partition("@")
    if not name.strip() or not version.strip():
        raise ValueError(f"expected NAME@VERSION, got {given!r}")
    return name.strip(), version.strip()


def run_id(name: str, version: str, started_at: datetime) -> str:
    """The id of a run: its target, and when it started. What an id cannot hold is a dash."""
    stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    run = re.sub(r"[^A-Za-z0-9._-]", "-", f"{name}-{version}-{stamp}")
    if not re.fullmatch(model.ID_PATTERN, run):
        raise ValueError(f"{name}@{version} is not a name a file can have")
    return run


def address(remote: str) -> str | None:
    """The HTTPS address of a repository, from the URL of a git remote.

    Only the two common forms are read, `git@host:owner/repository` and `https://host/owner/
    repository`, with or without `.git`. Anything else gives None, and nothing before the `@`
    is kept: an address can carry a credential, and a credential is not written into a file.
    """
    stripped = remote.strip().removesuffix(".git")
    ssh = re.fullmatch(r"(?:ssh://)?git@([^/:]+)[:/]([^/]+/[^/]+)", stripped)
    if ssh:
        return f"https://{ssh[1]}/{ssh[2]}"
    url = urlsplit(stripped)
    if url.scheme in ("http", "https") and url.hostname and re.fullmatch(r"/[^/]+/[^/]+", url.path):
        return f"{url.scheme}://{url.hostname}{url.path}"
    return None


class Reporter:
    """What one session saw, until the session ends and it is written as a run.

    The reporter is the plugin: pytest's plugin manager is given it, and calls its `pytest_*`
    methods as it calls any plugin's. `directory` is where the run is written, `given` the target
    as the option names it, or None for the mock, and `about` a line on the target. `root` is
    the root of the checkout, for git, and `env` the environment, which is read for a
    workflow's variables and for nothing else.
    """

    def __init__(
        self,
        directory: Path,
        given: str | None,
        about: str | None,
        root: Path,
        env: Mapping[str, str],
    ) -> None:
        self.directory = directory
        self.name, self.version = target(given)
        self.about = about if about is not None else (model.OWN_ABOUT if given is None else "")
        self.root = root
        self.env = env
        self.started_at = datetime.now(UTC)
        self.tests: dict[str, _Seen] = {}
        self.collected: list[pytest.Item] = []
        self.unimported: list[pytest.CollectReport] = []
        self.stopped: str | None = None
        # What is wrong with the target is wrong now, and not after the whole suite ran.
        run_id(self.name, self.version, self.started_at)
        try:
            model.Target(name=self.name, version=self.version, about=self.about)
        except ValidationError as error:
            raise ValueError(model.problem(error)) from None

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.unimported.append(report)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Every case the suite holds, kept for the end: one the session never gets to is found
        by this list, and written down as one that did not run."""
        self.collected = list(session.items)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item, call: pytest.CallInfo[None]
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        self.note(item, report)
        return report

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        self.stopped = stopped(session)
        path = self.write(exitstatus)
        terminal: Any = session.config.pluginmanager.get_plugin("terminalreporter")
        if terminal is not None:
            terminal.write_line(f"stuntllm results: wrote {path}")

    def note(self, item: pytest.Item, report: pytest.TestReport) -> None:
        """One phase of a test, setup, call or teardown, in whatever state it ended."""
        seen = self.tests.get(report.nodeid)
        if seen is None:
            line = report.location[1]
            seen = self.tests[report.nodeid] = _Seen(item, None if line is None else line + 1)
        seen.duration += report.duration
        if report.when == "call":
            seen.ran = True
        if report.failed:
            seen.problem, seen.failed_in = failure(report), report.when
        elif report.skipped:
            seen.skipped = reason(report)

    def write(self, exitstatus: int) -> Path:
        """Make the run of what was seen, write it, and say where.

        A case is passed only when its call came to an end without failing. A test the session
        left in the middle, as an interrupt does, and a test it never reached did not run: each
        is written down as `not_run`, with why, so that the run is never read as a suite smaller
        than it is.
        """
        why = self._why(exitstatus)
        cases = [_unimported(report) for report in self.unimported]
        cases.extend(self._case(nodeid, seen, why) for nodeid, seen in self.tests.items())
        for item in self.collected:
            if item.nodeid not in self.tests:
                at = item.location[1]
                cases.append(
                    self._case(item.nodeid, _Seen(item, None if at is None else at + 1), why)
                )
        run = model.Run(
            id=run_id(self.name, self.version, self.started_at),
            started_at=self.started_at,
            finished_at=datetime.now(UTC),
            target=model.Target(name=self.name, version=self.version, about=self.about),
            mock=model.Mock(
                version=__version__, commit=self._commit(), repository=self._repository()
            ),
            complete=exitstatus not in INCOMPLETE
            and not any(case.outcome is model.Outcome.NOT_RUN for case in cases),
            exit_status=exitstatus,
            environment={"python": platform.python_version(), "system": platform.platform()},
            run_url=self._run_url(),
            cases=cases,
        )
        path = self.directory / f"{run.id}.json"
        model.save(run, path)
        return path

    def _case(self, nodeid: str, seen: _Seen, why: str) -> model.Case:
        """The case of one test, from what its phases said and from why the session stopped.

        A test whose call failed failed. One whose setup or teardown failed could not be run as
        it is: it is `errored`, whatever its call came to. A test with no failure and a phase
        that skipped is `skipped`, with why. One whose call came to an end and did not fail is
        `passed`. The rest did not run to the end of their call, and are `not_run`, with `why`.
        """
        outcome, message, detail = _outcome(seen, why)
        path = nodeid.partition("::")[0]
        group, kind = place(path)
        return model.Case(
            id=nodeid,
            group=group,
            kind=kind,
            name=nodeid.rpartition("::")[2],
            outcome=outcome,
            duration=seen.duration,
            title=title(seen.item),
            message=message,
            detail=detail,
            path=path,
            line=seen.line,
        )

    def _why(self, exitstatus: int) -> str:
        """Why a case did not run: what the session said when it stopped, and else how it ended."""
        if self.stopped:
            return scrub(f"the session stopped before this case ran: {self.stopped}")
        if exitstatus == pytest.ExitCode.INTERRUPTED:
            return "the session was interrupted before this case ran"
        return f"the session ended before this case ran (exit status {exitstatus})"

    def _commit(self) -> str | None:
        """The commit the tests ran at: the one a workflow names, else the checkout's own."""
        named = self.env.get("GITHUB_SHA")
        if named:
            return named
        done = _git(self.root, "rev-parse", "HEAD")
        if done is None:
            return None
        return done.strip() or None

    def _repository(self) -> str | None:
        """Where the tests are published: a workflow's repository, else the `origin` remote."""
        server, repository = self.env.get("GITHUB_SERVER_URL"), self.env.get("GITHUB_REPOSITORY")
        if server and repository:
            return f"{server}/{repository}"
        remote = _git(self.root, "remote", "get-url", "origin")
        return address(remote) if remote is not None else None

    def _run_url(self) -> str | None:
        """The page of the workflow run, when a workflow made this run."""
        server, repository = self.env.get("GITHUB_SERVER_URL"), self.env.get("GITHUB_REPOSITORY")
        run = self.env.get("GITHUB_RUN_ID")
        if server and repository and run:
            return f"{server}/{repository}/actions/runs/{run}"
        return None


def _unimported(report: pytest.CollectReport) -> model.Case:
    """A file that failed to import, as a case: `errored`, before every other case."""
    message, text = failure(report)
    return model.Case(
        id=report.nodeid,
        group=COLLECTION,
        kind=COLLECTION,
        name=report.nodeid,
        outcome=model.Outcome.ERRORED,
        duration=getattr(report, "duration", 0.0),
        message=message,
        detail=text,
        path=report.nodeid,
    )


class _Seen:
    """What the phases of one test said, put together.

    `ran` says that its call came to an end, in a report. A test whose call raised an interrupt
    has none, as a test the session never reached has no report at all.
    """

    def __init__(self, item: pytest.Item, line: int | None) -> None:
        self.item = item
        self.line = line
        self.duration = 0.0
        self.ran = False
        self.problem: tuple[str, str] | None = None
        self.failed_in: str | None = None
        self.skipped: str | None = None


def _outcome(seen: _Seen, why: str) -> tuple[model.Outcome, str | None, str | None]:
    """`(outcome, message, detail)` of a test, by the rule in `Reporter._case`."""
    if seen.problem is not None:
        failed = model.Outcome.FAILED if seen.failed_in == "call" else model.Outcome.ERRORED
        return failed, seen.problem[0], seen.problem[1]
    if seen.skipped is not None:
        return model.Outcome.SKIPPED, seen.skipped, None
    if seen.ran:
        return model.Outcome.PASSED, None, None
    return model.Outcome.NOT_RUN, why, None


def stopped(session: pytest.Session) -> str | None:
    """Why a session stopped before its end, in its own words: it stopped at as many failures as
    it was allowed, or it was interrupted. None when it said nothing."""
    for told in (session.shouldfail, session.shouldstop):
        if told:
            return str(told)
    return None


def failure(report: pytest.CollectReport | pytest.TestReport) -> tuple[str, str]:
    """`(message, text)` of a report that failed: why in one line, and all of it.

    The text is what pytest prints for the failure, with the home directory written as `~`, and
    it is cut at `MAX_DETAIL`.
    """
    return scrub(_line(report).partition("\n")[0].strip()), cut(scrub(told(report)))


def reason(report: pytest.TestReport) -> str:
    """Why a test was skipped, as pytest tells it, without the `Skipped:` it leads with: the page
    says that a case was skipped beside the reason."""
    expected = getattr(report, "wasxfail", None)
    if expected is not None:
        return f"xfail: {expected}"
    return scrub(_line(report).partition("\n")[0].strip()).removeprefix("Skipped: ") or "skipped"


def told(report: pytest.CollectReport | pytest.TestReport) -> str:
    """All that a report says, as text. A skip is told as where it was, and why."""
    if isinstance(report.longrepr, tuple):
        return f"{report.longrepr[0]}:{report.longrepr[1]}: {report.longrepr[2]}"
    return report.longreprtext


def _line(report: pytest.CollectReport | pytest.TestReport) -> str:
    """The line a report leads with: the exception's message, a skip's reason, or its first."""
    longrepr = report.longrepr
    if isinstance(longrepr, tuple):
        return str(longrepr[2])
    message: str | None = getattr(getattr(longrepr, "reprcrash", None), "message", None)
    return message or report.longreprtext.partition("\n")[0]


def title(item: pytest.Item) -> str | None:
    """The first paragraph of a test's docstring, on one line: None when it has none."""
    if not isinstance(item, pytest.Function):
        return None
    doc = inspect.getdoc(item.obj)
    if not doc:
        return None
    return " ".join(doc.partition("\n\n")[0].split())[:MAX_TITLE]


def scrub(text: str) -> str:
    """Text with the home directory written as `~`: whose machine it was is not published."""
    home = str(Path.home())
    return text.replace(home, "~") if home else text


def cut(text: str) -> str:
    if len(text) <= MAX_DETAIL:
        return text
    return text[:MAX_DETAIL] + f"\n… cut here: {len(text) - MAX_DETAIL} more characters"


def _git(root: Path, *arguments: str) -> str | None:
    """What git printed for a command run in the checkout, or None when it could not say."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("stuntllm results", "the run as a file, for the results site")
    group.addoption(
        RESULTS,
        metavar="DIR",
        default=None,
        help="write the run to this folder as one JSON file, however the tests come out",
    )
    group.addoption(
        TARGET,
        metavar="NAME@VERSION",
        default=None,
        help=f"what was tested (default: {MOCK}@<its version>)",
    )
    group.addoption(
        ABOUT,
        metavar="TEXT",
        default=None,
        help="one line on what the target is, printed under its name on the page",
    )


def pytest_configure(config: pytest.Config) -> None:
    directory: str | None = config.getoption(RESULTS)
    if directory is None:
        return
    try:
        reporter = Reporter(
            Path(directory),
            config.getoption(TARGET),
            config.getoption(ABOUT),
            config.rootpath,
            os.environ,
        )
    except ValueError as error:
        raise pytest.UsageError(f"{TARGET}: {error}") from None
    config.pluginmanager.register(reporter, name=PLUGIN)
