"""The site that shows runs: a page per group, the matrix of groups by target, and the history.

    python -m stuntllm.results site runs/ --out site/results

Every link in it is relative to its page. The site is served under a path of a host, as
`owner.github.io/repository/results/` is, and the same files are opened from a folder on a
machine: a link from the root would work in one of the two and not in the other. It has no
script and nothing from another host: one stylesheet beside the pages.

A column is a target at a version, and it shows its latest run. The runs kept after it are the
history, each with a page of its own, and they are published as one bundle, `data/runs.json`,
for the next build to find and to build on. A build keeps the newest runs of a target, `KEEP` of
them, and leaves the rest out of its pages and of the bundle, so that the bundle does not grow
for ever.

Every page is made before the first one is written, so that a run the site cannot show leaves
the folder as it was.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

from stuntllm import coverage
from stuntllm.results import drift, model
from stuntllm.results.model import ID_PATTERN, Case, Mock, Outcome, ResultsError, Run, Target

KEEP = 30
"""How many runs of a target a build keeps: the newest. The rest are left out."""

SLOWEST = 10
"""How many of a run's slowest cases its page lists."""

ORDER = (
    Outcome.FAILED,
    Outcome.ERRORED,
    Outcome.LOOSER,
    Outcome.UNSUPPORTED,
    Outcome.SKIPPED,
    Outcome.NOT_RUN,
    Outcome.PASSED,
)
"""The outcomes from the worst to the best. The first of them in a cell is what its colour says.
A case that did not run sits between a skip and a pass: none of the target's doing, and no pass
either, so a cell that holds one is never coloured as one where all is well."""

COUNTED = (
    Outcome.PASSED,
    Outcome.FAILED,
    Outcome.ERRORED,
    Outcome.SKIPPED,
    Outcome.UNSUPPORTED,
    Outcome.LOOSER,
    Outcome.NOT_RUN,
)
"""The outcomes as the tables count them, a column each."""

SAID = {
    Outcome.PASSED: "passed",
    Outcome.FAILED: "failed",
    Outcome.ERRORED: "errored",
    Outcome.SKIPPED: "skipped",
    Outcome.UNSUPPORTED: "unsupported",
    Outcome.LOOSER: "looser",
    Outcome.NOT_RUN: "not run",
}
"""How an outcome is said on a page."""

MEANS = {
    Outcome.PASSED: "when its check held",
    Outcome.FAILED: "when its check did not hold",
    Outcome.ERRORED: "when it could not reach its check",
    Outcome.SKIPPED: "when the suite chose not to run it",
    Outcome.UNSUPPORTED: "when the target has no way to run it",
    Outcome.LOOSER: "when the target took what the vendor refuses",
    Outcome.NOT_RUN: "when the session ended before it ran to its end",
}
"""What an outcome says of a case, for a reader who has none of the format in mind."""

SITE = "stuntllm test results"
"""What every page is titled after, and what its top line says: the site's own name."""

INTRO = (
    "<p>Each column is a <strong>target</strong> at one version: an LLM gateway, a client SDK "
    "or a coding agent tested against the mock, a <code>stuntllm check</code> of one of its "
    "protocols, or the mock itself, whose cases say how it behaves and nothing about a gateway. "
    "A cell is how the target\u2019s <em>latest run</em> came out; the runs before it are in the "
    "history at the bottom of the page.</p>"
    "<p>A <strong>pass</strong> means that, against the mock\u2019s scripted answers, the target "
    "did what its case asked. No case talks to a real provider, so a pass is a statement about "
    "the target and the mock together, and none about a provider.</p>"
)
"""What the first page says a reader is looking at, and what a pass means."""

MATRIX_INTRO = (
    "<p>For each target, the cases that passed out of the cases its latest run has in the "
    "group, and what else came of them. A group\u2019s name opens its page.</p>"
)
"""What the matrix of groups by target shows."""

GROUP_INTRO = (
    "<p>Every case of the group, by target, in each target\u2019s latest run. A cell that is "
    "not a pass leads to its reason, on the page of the run it came from.</p>"
)
"""What a group's page shows."""

NO_CASE = "<p>No latest run has a case, so there is no group to show.</p>"
"""What stands in for the matrix when every latest run is empty."""

DASH = "\u2014"
"""What a cell says when the run has no such case."""

NONE = f'<td class="o o-none">{DASH}<span class="sr-only"> not in this run</span></td>'
"""A case the run does not have. The dash is for the eye and the words for a screen reader."""


def word(outcome: Outcome) -> str:
    """An outcome as a page says it: `not run`, and not `not_run`."""
    return SAID[outcome]


def _head(text: str, kind: str = "") -> str:
    """The header of a column. Its scope is said, for a screen reader, and a column of numbers
    is right-aligned under its header."""
    scope = ' scope="col"'
    klass = f' class="{kind}"' if kind else ""
    return f"<th{scope}{klass}>{text}</th>"


def _legend() -> str:
    """How to read a cell, made of the outcomes so that none of them is left out."""
    came_out = [
        f'<span class="o o-{outcome.value}">{word(outcome)}</span> {MEANS[outcome]}'
        for outcome in COUNTED
        if outcome is not Outcome.NOT_RUN
    ]
    left = Outcome.NOT_RUN
    return (
        '<p class="legend">A case comes out '
        + ", or ".join([", ".join(came_out[:-1]), came_out[-1]])
        + f'. A case is <span class="o o-{left.value}">{word(left)}</span> {MEANS[left]}. '
        + "A cell that reads "
        + f'<span class="o o-none">{DASH}</span> is a case the target\u2019s run did not '
        "have.</p>"
    )


LEGEND = _legend()
"""How to read a cell. An outcome is never a colour alone: every cell says it in a word."""

_COUNT_HEAD = tuple(_head(word(outcome).capitalize(), "n") for outcome in COUNTED)
"""A column for each outcome, as the targets table and the history count them."""

HEAD_TARGETS = (
    _head("Target"),
    _head("Latest run"),
    _head("Mock"),
    *_COUNT_HEAD,
    _head("Time", "n"),
)
"""The columns of the targets table: what was tested, and how its latest run came out."""

HEAD_RUNS = (_head("Started"), _head("Target"), _head("Mock"), *_COUNT_HEAD, _head("Time", "n"))
"""The columns of the history table: one run, and how it came out."""

HEAD_CASES = (_head("Kind"), _head("Case"), _head("Came out"))
"""The columns of a run's tables."""

HEAD_SLOW = (_head("Case"), _head("Took", "n"))
"""The columns of the table of a run's slowest cases."""


COVERAGE_LINK = '<p><a href="coverage.html">Coverage by protocol and operation</a></p>'
"""The first page's way to the coverage table, when the site has one."""

COVERAGE_INTRO = (
    "<p>What the mock serves, and how far each answer can be trusted. <strong>Spec</strong>: the "
    "mock refuses a request the vendor would refuse. <strong>Parsed by</strong>: an official "
    "SDK\u2019s conformance test got an answer of the operation. <strong>Tested by</strong>: a "
    "target\u2019s compatibility test reached it.</p>"
)

UNOBSERVED = "This build saw no test run, so what parsed and tested each operation is not said."

HEAD_COVERAGE = (_head("Operation"), _head("Spec"), _head("Parsed by"), _head("Tested by"))


DRIFT_LINK = '<p><a href="drift.html">The mock against the vendors\u2019 specs</a></p>'
"""The first page's way to the spec diff, when the site has one."""

DRIFT_INTRO = (
    "<p>Every night the vendors\u2019 machine-readable specs are compared with the request "
    "specs, the samples and the streams of the mock. <strong>spec-lacks</strong> is a request "
    "field the vendor has and the mock does not name, <strong>vendor-lacks</strong> the "
    "reverse, <strong>sample-refused</strong> a sample answer the vendor\u2019s schema refuses, "
    "<strong>event-</strong> a stream event on one side only, <strong>upstream-</strong> a "
    "change at the vendor since the repository\u2019s inventory.</p>"
)

HEAD_DRIFT_NEW = (_head("Name"), _head("Kind"), _head("Detail"))
HEAD_DRIFT_KNOWN = (_head("Name"), _head("Kind"), _head("Why it is accepted"))


@dataclass(frozen=True)
class Built:
    """What a build made, in numbers."""

    targets: int
    """How many targets the site has a column for."""

    runs: int
    """How many runs the site kept, and published in its bundle."""

    groups: int
    """How many groups have a page."""

    pages: int
    """How many pages were written, the first page among them."""

    dropped: int
    """How many runs were older than the newest kept of their target."""

    def __str__(self) -> str:
        told = (
            f"{_many(self.targets, 'target')}, {_many(self.groups, 'group')}, "
            f"{_many(self.pages, 'page')}, {_many(self.runs, 'run')} kept"
        )
        if self.dropped:
            told += f", {_many(self.dropped, 'run')} left out as the oldest"
        return told


class Column:
    """A target as the site shows it: its latest run in every table, and the runs kept after it.

    The runs are the newest first, so the latest is `runs[0]`. `cases` is the latest run's cases
    by id.
    """

    def __init__(self, runs: Sequence[Run]) -> None:
        self.runs = sorted(runs, key=_newest, reverse=True)
        self.latest = self.runs[0]
        self.cases = {case.id: case for case in self.latest.cases}
        self.at = {case.id: str(number) for number, case in enumerate(self.latest.cases)}
        """Where each case sits on the run's page: the `id` of its row, for a link to lead to."""

    @property
    def target(self) -> Target:
        return self.latest.target

    @property
    def order(self) -> tuple[list[int | str], list[int | str]]:
        """Where the column sorts among the others: by the target's name, then its version."""
        return _version(self.target.name), _version(self.target.version)


def build(
    runs: Iterable[Run],
    out: Path,
    *,
    keep: int = KEEP,
    table: coverage.Table | None = None,
    diff: drift.Report | None = None,
) -> Built:
    """Write the site of these runs to `out`, which is a new folder or an empty one.

    The folder has to be empty because the site is published as it is: a page left in it by an
    earlier build would be published with the new pages. Two runs of one id that differ raise
    `ResultsError`, and so does an empty list of runs: a site of nothing would read as a suite
    that has no case. `table` is the coverage table and `diff` the report of the spec diff;
    each gets a page of its own.
    """
    held = model.merge(runs)
    columns, dropped = _columns(held, keep)
    groups = _groups(columns)
    names = {group: _slug(group) for group in groups}
    _apart(names)
    _empty(out)
    built = datetime.now(UTC)
    linked = [] if table is None else [COVERAGE_LINK]
    if diff is not None:
        linked.append(DRIFT_LINK)
    pages = [("index.html", _index(columns, groups, names, built, linked))]
    if table is not None:
        pages.append(("coverage.html", _coverage(table, built)))
    if diff is not None:
        pages.append(("drift.html", _drift(diff, built)))
    pages += [
        (f"groups/{names[group]}.html", _group(group, ids, columns, names, built))
        for group, ids in groups.items()
    ]
    pages += [(f"runs/{run.id}.html", _run(run, names, built)) for c in columns for run in c.runs]
    kept = [run for column in columns for run in column.runs]
    css = stylesheet()
    for relative, text in pages:
        _write(out, relative, text)
    _write(out, "style.css", css)
    model.save_bundle(kept, out / "data" / "runs.json")
    if table is not None:
        coverage.save(table, out / "data" / "coverage.json")
    if diff is not None:
        # Kept with the site, so that a build with no diff of its own shows the last one.
        _write(out, "data/spec-drift.json", diff.model_dump_json(indent=1) + "\n")
    return Built(
        targets=len(columns),
        runs=len(kept),
        groups=len(groups),
        pages=len(pages),
        dropped=dropped,
    )


def stylesheet() -> str:
    """The one stylesheet of the site, as it ships with the package."""
    return files("stuntllm.results").joinpath("style.css").read_text(encoding="utf-8")


def _columns(runs: Sequence[Run], keep: int) -> tuple[list[Column], int]:
    """The targets as columns, by name and by version, each keeping its newest `keep` runs, and
    how many runs were older than that."""
    if not runs:
        raise ResultsError("runs", "there is no run to build the site from")
    if keep < 1:
        raise ResultsError("keep", "expected 1 or more")
    by_target: dict[str, list[Run]] = {}
    for run in runs:
        by_target.setdefault(run.target.key, []).append(run)
    columns, dropped = [], 0
    for same in by_target.values():
        newest = sorted(same, key=_newest, reverse=True)
        columns.append(Column(newest[:keep]))
        dropped += len(newest) - len(newest[:keep])
    columns.sort(key=lambda column: column.order)
    return columns, dropped


def _groups(columns: Sequence[Column]) -> dict[str, list[str]]:
    """The case ids of every group, by group name and each once: in the order of the first
    column that has it, the columns in the order they are shown in."""
    groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    for column in columns:
        for case in column.latest.cases:
            if case.id not in seen:
                seen.add(case.id)
                groups.setdefault(case.group, []).append(case.id)
    return dict(sorted(groups.items(), key=lambda group: group[0].lower()))


def _slug(name: str) -> str:
    """What a name is called in a file of the site: itself when it is safe for a path, and a
    digest of it when it is not, so that two names never come to share a page."""
    if re.fullmatch(ID_PATTERN, name):
        return name
    return hashlib.sha256(name.encode()).hexdigest()[:12]


def _apart(names: dict[str, str]) -> None:
    """See that no two groups are called the same in a file: one would take the other's page."""
    told: dict[str, str] = {}
    for group, name in names.items():
        other = told.setdefault(name.lower(), group)
        if other != group:
            raise ResultsError(group, f"is called the same as {other} in a file of the site")


def _empty(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ResultsError(str(out), "is not an empty folder: an earlier site is in it")


def _write(out: Path, relative: str, text: str) -> None:
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# --- the pages ---


def _index(
    columns: Sequence[Column],
    groups: dict[str, list[str]],
    names: dict[str, str],
    built: datetime,
    linked: Sequence[str] = (),
) -> str:
    """The first page: the targets, the matrix of groups by target, and the history."""
    matrix = _matrix(columns, groups, names) if groups else NO_CASE
    body = "".join(
        [
            "<h1>Test results</h1>",
            INTRO,
            *linked,
            LEGEND,
            '<section id="targets"><h2>Targets</h2>',
            _table(HEAD_TARGETS, [_target(column) for column in columns], "targets", "Targets"),
            "</section>",
            '<section id="groups"><h2>Groups</h2>',
            MATRIX_INTRO,
            matrix,
            "</section>",
            '<section id="history"><h2>History</h2>',
            _history(columns),
            "</section>",
        ]
    )
    return page(SITE, body, 0, built)


def _coverage(table: coverage.Table, built: datetime) -> str:
    """The coverage table's page: a table per protocol, a row per operation."""
    counts = table.summary()
    told = [
        "<h1>Coverage</h1>",
        '<p><a href="index.html">Test results</a></p>',
        (
            f'<p class="lead">{_many(counts["protocols"], "protocol")}, '
            f"{_many(counts['operations'], 'operation')}, {counts['held_to_a_spec']} held to "
            f"the vendor's request schema, {_many(counts['pinned_samples'], 'pinned sample')}. "
            f"Generated from stuntllm {esc(table.version)}. "
            'The same as <a href="data/coverage.json">JSON</a>.</p>'
        ),
        COVERAGE_INTRO,
    ]
    if not table.observed:
        told.append(f"<p>{UNOBSERVED}</p>")
    for protocol in table.protocols:
        rows = []
        for row in protocol.operations:
            routes = "".join(f'<span class="where">{esc(route)}</span>' for route in row.routes)
            seen = [
                esc(", ".join(found)) or DASH if table.observed else "not measured"
                for found in (row.sdks, row.targets)
            ]
            rows.append(
                f'<th scope="row" class="case">{esc(row.operation)}{routes}</th>'
                f"<td>{'yes' if row.request_spec else 'no'}</td>"
                + "".join(f"<td>{one}</td>" for one in seen)
            )
        told += [
            f"<h2>{esc(protocol.name)}</h2>",
            f"<p>Pinned samples: {protocol.pinned_samples}</p>",
            _table(HEAD_COVERAGE, rows, "cases", protocol.name),
        ]
    return page(f"Coverage \u00b7 {SITE}", "".join(told), 0, built)


def _drift(diff: drift.Report, built: datetime) -> str:
    """The spec diff's page: what is new first, then what is known and why."""
    new = [finding for finding in diff.findings if finding.known is None]
    known = [finding for finding in diff.findings if finding.known is not None]
    revisions = " \u00b7 ".join(f"{vendor}: {told}" for vendor, told in diff.revisions.items())
    told = [
        "<h1>Spec differences</h1>",
        '<p><a href="index.html">Test results</a></p>',
        (
            f'<p class="lead">Checked {esc(when(diff.checked_at))} against {esc(revisions)}. '
            f"{_many(len(new), 'new difference')}, {len(known)} known, "
            f"{_many(len(diff.stale), 'stale entry')}. "
            'The same as <a href="data/spec-drift.json">JSON</a>.</p>'
        ),
        DRIFT_INTRO,
    ]
    for title, findings in (("New", new), ("Known", known)):
        told.append(f"<h2>{title}</h2>")
        if not findings:
            told.append("<p>None.</p>")
            continue
        rows = [
            f'<th scope="row" class="case">{esc(f.name)}'
            f'<span class="where">{esc(f.vendor)} {esc(f.operation)}</span></th>'
            f'<td class="kind">{esc(f.kind)}</td><td>{esc(f.known or f.detail)}</td>'
            for f in findings
        ]
        head = HEAD_DRIFT_KNOWN if title == "Known" else HEAD_DRIFT_NEW
        told.append(_table(head, rows, "cases", title))
    if diff.stale:
        told.append("<h2>Stale entries of the known list</h2>")
        told.extend(f"<p>{esc(json.dumps(entry))}</p>" for entry in diff.stale)
    return page(f"Spec differences \u00b7 {SITE}", "".join(told), 0, built)


def _group(
    group: str,
    ids: Sequence[str],
    columns: Sequence[Column],
    names: dict[str, str],
    built: datetime,
) -> str:
    """A group's page: its cases by target."""
    head = [HEAD_CASES[0], _head("Case", "case"), *(_column(column) for column in columns)]
    rows = []
    for case_id in ids:
        owner = next(column for column in columns if case_id in column.cases)
        case = owner.cases[case_id]
        cells = []
        for column in columns:
            cell = column.cases.get(case_id)
            to = None if cell is None else f"../runs/{column.latest.id}.html#c{column.at[case_id]}"
            cells.append(_outcome(cell, to))
        rows.append(
            f'<td class="kind">{esc(case.kind)}</td>'
            f'<th scope="row" class="case">{_cased(case, owner.latest.mock)}</th>' + "".join(cells)
        )
    body = f"<h1>{esc(group)}</h1>{GROUP_INTRO}" + _table(head, rows, "cases by-target", group)
    return page(f"{group} \u00b7 {SITE}", body, 1, built)


def _run(run: Run, names: dict[str, str], built: datetime) -> str:
    """A run's page: how it was made, every case of it by group, and its slowest cases."""
    groups: dict[str, list[Case]] = {}
    for case in run.cases:
        groups.setdefault(case.group, []).append(case)
    told = [
        f"<h1>{_named(run.target, about=True)}</h1>",
        (
            f'<p class="lead">A run that started {esc(when(run.started_at))} and took '
            f"{esc(duration(run.duration))}.</p>"
        ),
        _facts(run, groups, names),
    ]
    at = {case.id: str(number) for number, case in enumerate(run.cases)}
    for group, cases in groups.items():
        told += [
            f'<h2 id="{_anchor(group, names)}">{esc(group)}</h2>',
            _table(
                HEAD_CASES,
                [_row(case, run.mock) for case in cases],
                "cases",
                group,
                ids=[at[case.id] for case in cases],
            ),
        ]
    slowest = sorted(run.cases, key=lambda case: case.duration, reverse=True)[:SLOWEST]
    if slowest:
        rows = [
            f'<th scope="row" class="case">{_cased(case, run.mock)}</th>'
            f'<td class="n">{esc(duration(case.duration))}</td>'
            for case in slowest
        ]
        told += [
            "<h2>The slowest cases</h2>",
            _table(HEAD_SLOW, rows, "cases", "The slowest cases"),
        ]
    return page(f"{run.target.key}, {when(run.started_at)} \u00b7 {SITE}", "".join(told), 1, built)


def _target(column: Column) -> str:
    """A row of the targets table: a target, and how its latest run came out."""
    run = column.latest
    return "".join(
        [
            f'<th scope="row">{_named(run.target, about=True)}</th>',
            f"<td>{_run_link(run, 0)}{_flag(run)}</td>",
            f"<td>{_mock(run.mock)}</td>",
            *_numbers(_counts(run)),
            f'<td class="n">{esc(duration(run.duration))}</td>',
        ]
    )


def _matrix(columns: Sequence[Column], groups: dict[str, list[str]], names: dict[str, str]) -> str:
    """The table of groups by target."""
    head = [_head("Group")]
    head += [_head(f"{_named(column.target)}{_flag(column.latest)}", "n") for column in columns]
    rows = []
    for group, ids in groups.items():
        cells = [_count([column.cases[i] for i in ids if i in column.cases]) for column in columns]
        link = f'<a href="groups/{names[group]}.html">{esc(group)}</a>'
        rows.append(f'<th scope="row">{link}</th>' + "".join(cells))
    return _table(head, rows, "matrix", "Groups by target")


def _history(columns: Sequence[Column]) -> str:
    """Every run kept, the newest first."""
    runs = sorted((run for column in columns for run in column.runs), key=_newest, reverse=True)
    rows = [
        "".join(
            [
                f'<th scope="row" class="n">{_run_link(run, 0)}{_flag(run)}</th>',
                f"<td>{esc(run.target.key)}</td>",
                f"<td>{_mock(run.mock)}</td>",
                *_numbers(_counts(run)),
                f'<td class="n">{esc(duration(run.duration))}</td>',
            ]
        )
        for run in runs
    ]
    return _table(HEAD_RUNS, rows, "history", "History")


def _facts(run: Run, groups: dict[str, list[Case]], names: dict[str, str]) -> str:
    """How a run was made, each fact under its name."""
    counts = _counts(run)
    came_out = ", ".join(
        f"{counts[outcome]} {word(outcome)}" for outcome in COUNTED if counts[outcome]
    )
    left = counts[Outcome.NOT_RUN]
    status = f"exit status {run.exit_status}"
    if run.complete:
        status = f"complete, {status}"
    elif left:
        status = f'<span class="flag">incomplete</span>: {_many(left, "case")} never ran, {status}'
    else:
        status = f'<span class="flag">incomplete</span>: the run did not finish whole, {status}'
    ran_on = " \u00b7 ".join(f"{key} {value}" for key, value in run.environment.items())
    made_by = (
        f'<a href="{esc(run.run_url)}">its workflow run</a>'
        if run.run_url
        else "no page of its own"
    )
    facts = [
        ("Came out", came_out or "no case"),
        ("Run", status),
        ("Mock", _mock(run.mock)),
        ("Ran on", esc(ran_on) if ran_on else "not recorded"),
        ("Made by", made_by),
    ]
    if len(groups) > 1:
        links = " \u00b7 ".join(
            f'<a href="#{_anchor(group, names)}">{esc(group)}</a>' for group in groups
        )
        facts.append(("Groups", links))
    pairs = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in facts)
    return f'<dl class="facts">{pairs}</dl>'


def _row(case: Case, mock: Mock) -> str:
    """A case on a run's page: what it is, and how it came out. The case is the header of its
    row, as it is what a row is about; the kind is said beside it."""
    told = (
        f'<td class="kind">{esc(case.kind)}</td>'
        f'<th scope="row" class="case">{_cased(case, mock)}</th>'
    )
    return told + _outcome(case)


# --- cells ---


def _counts(run: Run) -> Counter[Outcome]:
    return Counter(case.outcome for case in run.cases)


def _numbers(counts: Counter[Outcome]) -> list[str]:
    """One cell per outcome, with how many cases came out that way. A zero is muted, and shown:
    a count that is nothing reads as nothing, and not as a value that is missing."""
    return [
        f'<td class="n{" z" if not counts[outcome] else ""}">{counts[outcome]}</td>'
        for outcome in COUNTED
    ]


def _count(cases: Sequence[Case]) -> str:
    """A cell of the matrix: passed out of the cases the run has in the group, and what else
    came of them. Its colour is that of the worst outcome among them."""
    if not cases:
        return NONE
    counts = Counter(case.outcome for case in cases)
    rest = ", ".join(
        f"{counts[outcome]} {word(outcome)}"
        for outcome in ORDER
        if outcome is not Outcome.PASSED and counts[outcome]
    )
    worst = next(outcome for outcome in ORDER if counts[outcome])
    told = f'<span class="n">{counts[Outcome.PASSED]}/{len(cases)}</span>'
    if rest:
        told += f'\n<span class="rest">{esc(rest)}</span>'
    return f'<td class="g g-{worst.value}">{told}</td>'


def _outcome(case: Case | None, to: str | None = None) -> str:
    """A cell of a case: the outcome in a word, and for one that is not a pass, its reason.
    On a run's page the reason opens under the word, in the room the column has. On a group's
    page, where a target's column is only as wide as its word, the cell leads to the reason,
    on the page of the run it came from, by `to`. A case that says neither a message nor a
    detail has no reason to read, and its cell is the word alone."""
    if case is None:
        return NONE
    outcome = case.outcome
    if outcome is Outcome.PASSED:
        return f'<td class="o o-passed">{word(outcome)}</td>'
    line = ""
    if case.message:
        line = f'<span class="msg" title="{esc(case.message)}">{esc(case.message)}</span>'
    elif case.detail in (None, ""):
        return f'<td class="o o-{outcome.value}">{word(outcome)}</td>'
    if to is None:
        return (
            f'<td class="o o-{outcome.value}"><details><summary><span class="word">'
            f"{word(outcome)}</span>{line}</summary>"
            f'<div class="reason">{_reason(case)}</div></details></td>'
        )
    return (
        f'<td class="o o-{outcome.value}"><a class="why" href="{esc(to)}">'
        f'<span class="word">{word(outcome)}</span>{line}</a></td>'
    )


def _reason(case: Case) -> str:
    """All a case says of why it did not pass: its message, and the rest under it."""
    told = f"<p>{esc(case.message)}</p>" if case.message else ""
    if case.detail not in (None, ""):
        told += f"\n<pre>{esc(_detail(case.detail))}</pre>"
    return told or "<p>No reason was given.</p>"


def _cased(case: Case, mock: Mock) -> str:
    """What a case is: its name, a line on it when it has one, and where its test is written."""
    told = [_test_name(case.name)]
    if case.title:
        told.append(f'<span class="title">{esc(case.title)}</span>')
    told.append(f'<span class="where">{_source(case, mock)}</span>')
    return "".join(told)


def _test_name(name: str) -> str:
    """A test's name, in the parts a line may break between: each word of the name with the `_`
    that joins it to the next, and what the test was given, in brackets, as one. A name is one
    long word to a browser, which breaks it anywhere a line ends; the parts break where the name
    is read in words. A part too long for the column by itself breaks inside."""
    test, bracket, given = name.partition("[")
    parts = _WORDS.findall(test) + [bracket + given] * bool(bracket)
    told = "".join(f'<span class="part">{esc(part)}</span>' for part in parts)
    return f'<span class="name">{told}</span>'


def _source(case: Case, mock: Mock) -> str:
    """Where a case's test is written: a link when the run says where the repository is, to the
    commit the run was made at."""
    where = esc(case.label)
    if case.path and mock.repository and mock.commit:
        line = f"#L{case.line}" if case.line else ""
        return _link(f"{mock.repository}/blob/{mock.commit}/{case.path}{line}", where)
    return where


def _mock(mock: Mock) -> str:
    """The mock a run's answers came from: its version, and the commit when the run has it."""
    if not mock.commit:
        return esc(mock.version)
    commit = esc(mock.commit[:7])
    if mock.repository:
        return f"{esc(mock.version)}, {_link(f'{mock.repository}/commit/{mock.commit}', commit)}"
    return f"{esc(mock.version)}, {commit}"


def _link(address: str, text: str) -> str:
    """A link to another site. What it says is written for a page by its caller."""
    return f'<a href="{esc(address)}">{text}</a>'


def _named(target: Target, *, about: bool = False) -> str:
    """A target's name and version, and what it is when it is said."""
    told = f'{esc(target.name)}<span class="version">{esc(target.version)}</span>'
    if about and target.about:
        told += f'<span class="about">{esc(target.about)}</span>'
    return told


def _column(column: Column) -> str:
    """A target as the head of its column, with when its latest run started."""
    latest = column.latest
    return "".join(
        [
            '<th scope="col">',
            _named(column.target),
            f'<span class="sub">{_run_link(latest, 1)}{_flag(latest)}</span>',
            "</th>",
        ]
    )


def _run_link(run: Run, depth: int) -> str:
    return f'<a href="{"../" * depth}runs/{run.id}.html">{esc(when(run.started_at))}</a>'


def _flag(run: Run) -> str:
    """A mark on a run that did not finish whole. What it says on hover is what its page says
    under `Run`."""
    if run.complete:
        return ""
    left = sum(case.outcome is Outcome.NOT_RUN for case in run.cases)
    told = f"{_many(left, 'case')} never ran" if left else "the run did not finish whole"
    return f' <span class="flag" title="{told}: exit status {run.exit_status}">incomplete</span>'


def _anchor(group: str, names: dict[str, str]) -> str:
    return f"g-{names.get(group) or _slug(group)}"


# --- parts every page has ---


def page(title: str, body: str, depth: int, built: datetime) -> str:
    """A whole page.

    `depth` is how many folders down the page sits from the root of the site. A link to the
    root starts with that many `../`, so the pages work under any path and from any folder.

    A page is written to parse as XML as well as as HTML, with its empty elements closed: the
    tests of the site read it as a tree.
    """
    up = "../" * depth
    brand = f'<a href="{up}index.html">{SITE}</a>' if depth else SITE
    return "".join(
        [
            "<!DOCTYPE html>\n",
            '<html lang="en">\n<head>\n',
            '<meta charset="utf-8" />\n',
            '<meta name="viewport" content="width=device-width, initial-scale=1" />\n',
            f"<title>{esc(title)}</title>\n",
            f'<link rel="stylesheet" href="{up}style.css" />\n',
            "</head>\n<body>\n",
            f'<header class="top"><p class="brand">{brand}</p></header>\n',
            "<main>\n",
            body,
            "\n</main>\n",
            (
                f"<footer>Built {esc(when(built))}. The runs these pages show are published "
                f'as <a href="{up}data/runs.json">runs.json</a>.</footer>\n'
            ),
            "</body>\n</html>\n",
        ]
    )


def _table(
    head: Sequence[str],
    rows: Sequence[str],
    kind: str,
    caption: str,
    ids: Sequence[str] | None = None,
) -> str:
    """A table in a box of its own, which scrolls sideways on a narrow screen, so that a wide
    table never makes the page scroll. Its name is for a screen reader. `ids` names each row
    when another page leads to one of them, as a group's page leads to a case of a run."""
    if ids is None:
        body = "".join(f"<tr>{row}</tr>" for row in rows)
    else:
        body = "".join(
            f'<tr id="c{esc(one)}">{row}</tr>' for row, one in zip(rows, ids, strict=True)
        )
    return "".join(
        [
            f'<div class="scroll"><table class="{kind}">',
            f'<caption class="sr-only">{esc(caption)}</caption>',
            "<thead><tr>",
            "".join(head),
            "</tr></thead><tbody>",
            body,
            "</tbody></table></div>\n",
        ]
    )


# --- small ways of writing things ---


def esc(text: object) -> str:
    """Text for a page, with what HTML would read as markup written as itself, and without a
    control character, of which a page has no use: each is written as U+FFFD."""
    return html.escape(_CONTROL.sub("\ufffd", str(text)), quote=True)


_WORDS = re.compile(r"[^_]+_?|_+")
"""The words of a test's name, each with the `_` that joins it to the next one."""

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
"""The characters XML does not take, other than a tab, a line feed and a carriage return."""


def _detail(detail: object) -> str:
    if isinstance(detail, str):
        return detail
    return json.dumps(detail, indent=2, ensure_ascii=False)


def when(at: datetime) -> str:
    """A time to the minute, in UTC. The zone is named: the pages are read from anywhere."""
    return at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def duration(seconds: float) -> str:
    """A time in the one unit that fits it: milliseconds under a second, then seconds, then
    minutes and seconds, then hours and minutes."""
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} m {rest:02d} s"
    return f"{minutes // 60} h {minutes % 60:02d} m"


def _many(count: int, noun: str) -> str:
    if count != 1:
        noun = f"{noun[:-1]}ies" if noun.endswith("y") else f"{noun}s"
    return f"{count} {noun}"


def _newest(run: Run) -> tuple[datetime, str]:
    return run.started_at, run.id


def _version(text: str) -> list[int | str]:
    """A name or a version to sort by, its numbers as numbers: `1.10` is after `1.9`."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text.lower())]
