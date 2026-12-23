"""site: the pages a build writes, read as a reader reads them and as a tree."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from stuntllm import coverage
from stuntllm.results import drift, model, site
from stuntllm.results.model import Outcome, ResultsError, Run
from stuntllm.results.tests import pages, samples

COLUMNS = ["litellm@1.75.5", "litellm@1.77.4", "stuntllm@0.1.0"]
"""The targets of the cast, in the order the site shows them."""

COUNTS = ["Passed", "Failed", "Errored", "Skipped", "Unsupported", "Looser", "Not run"]
"""How the tables count a run: a column for each way a case can come out."""

OLD_AT, OWN_AT, NEW_AT = ("2026-12-08 06:06 UTC", "2026-12-11 06:06 UTC", "2026-12-13 12:06 UTC")
"""When the three runs of the cast started, as a page says it."""

FILES = [
    "data/runs.json",
    "groups/core.html",
    "groups/gemini.html",
    "index.html",
    f"runs/{samples.OLD}.html",
    f"runs/{samples.NEW}.html",
    f"runs/{samples.OWN}.html",
    "style.css",
]
"""Every file of a site of the cast, in the order a folder lists them."""

Element = pages.Element

LEGEND = (
    "A case comes out passed when its check held, failed when its check did not hold, errored "
    "when it could not reach its check, skipped when the suite chose not to run it, "
    "unsupported when the target has no way to run it, or looser when the target took what the "
    "vendor refuses. A case is not run when the session "
    "ended before it ran to its end. A cell that reads — is a case the target\u2019s run did not "
    "have."
)
"""What the first page tells a reader who has none of the format in mind."""


@pytest.fixture
def built(tmp_path: Path) -> Path:
    """A site of the cast, written to a folder of its own."""
    out = tmp_path / "site"
    site.build(samples.cast(), out)
    return out


def tables(page: Path, kind: str) -> list[list[list[Element]]]:
    """The tables of a kind on a page, each as its rows, each row as its cells. The head is the
    first row of each."""
    found = pages.found(pages.read(page), "table", **{"class": kind})
    return [[list(row) for row in table.iter("tr")] for table in found]


def table(page: Path, kind: str) -> list[list[Element]]:
    """The one table of a kind on a page."""
    [found] = tables(page, kind)
    return found


def said(cells: list[Element]) -> list[str]:
    return [pages.said(cell) for cell in cells]


def named(cell: Element) -> str:
    """What a cell says of a target, and no more: `name@version`."""
    return f"{cell.text}@{pages.said(cell[0])}"


def flags(cell: Element) -> list[Element]:
    return pages.found(cell, "span", **{"class": "flag"})


def case_cell(cell: Element) -> tuple[str, str | None, str | None]:
    """`(word, line, to)` of a cell of a case on a group's page. A pass and a case the run
    does not have have no line and lead nowhere; one that is not a pass says why in a line and
    leads to its reason, on the page of the run it came from."""
    link = cell.find("a")
    if link is None:
        return pages.said(cell), None, None
    [word, *rest] = list(link)
    return (
        pages.said(word),
        pages.said(rest[0]) if rest else None,
        link.get("href"),
    )


def facts(root: Element) -> dict[str, Element]:
    """What a run's page says of how it was made, each fact's value by its name."""
    return {
        pages.said(pair[0]): pair[1]
        for pair in root.iter("div")
        if len(pair) == 2 and pair[0].tag == "dt"
    }


# --- what a build writes ---


def test_a_build_writes_a_page_per_group_and_per_run_and_the_bundle(tmp_path: Path) -> None:
    """Every page the site is made of, the stylesheet, and the runs it kept as one bundle. What
    a build says of itself is what it wrote."""
    out = tmp_path / "site"
    made = site.build(samples.cast(), out)
    assert (made.targets, made.runs, made.groups, made.pages, made.dropped) == (3, 3, 2, 6, 0)
    assert str(made) == "3 targets, 2 groups, 6 pages, 3 runs kept"
    files = sorted(str(path.relative_to(out)) for path in out.rglob("*") if path.is_file())
    assert files == FILES
    assert model.read(out / "data" / "runs.json") == [
        samples.stopped(),
        samples.gateway(),
        samples.own(),
    ]


def test_every_page_is_well_formed_has_no_script_and_links_where_it_says(built: Path) -> None:
    """A page opens from a folder and under any path: each of its links is relative to the page,
    and lands on a file of the site, on a place in the page, or on the repository a run names.
    Nothing runs on a page, and nothing is loaded from another host."""
    for page in pages.pages(built):
        text = page.read_text(encoding="utf-8")
        assert text.startswith("<!DOCTYPE html>\n"), page
        root = pages.read(page)
        assert (root.tag, root.get("lang")) == ("html", "en"), page
        assert not [element for element in root.iter() if element.tag in ("script", "iframe")]
        assert text.count("<link") == 1, page
        for _, address in pages.links(page):
            if address.startswith(samples.REPOSITORY):
                continue
            where, _, fragment = address.partition("#")
            assert not where.startswith(("/", "http:", "https:")), (page, address)
            if where:
                assert (page.parent / where).is_file(), (page, address)
            if fragment:
                landing = pages.read(page.parent / where) if where else root
                assert [element for element in landing.iter() if element.get("id") == fragment], (
                    page,
                    address,
                )


def test_a_page_one_folder_down_links_to_the_root_through_it(built: Path) -> None:
    """The site is published under a path of a host, and opened from a folder. Both work only
    when a page says where the root is from where it stands."""
    depth = {
        "index.html": (
            "style.css",
            "data/runs.json",
            "groups/gemini.html",
            f"runs/{samples.NEW}.html",
        ),
        "groups/gemini.html": ("../style.css", "../index.html", f"../runs/{samples.OWN}.html"),
        f"runs/{samples.NEW}.html": ("../style.css", "../index.html", "../data/runs.json"),
    }
    for relative, expected in depth.items():
        addresses = [address for _, address in pages.links(built / relative)]
        for address in expected:
            assert address in addresses, (relative, address)


def test_the_stylesheet_is_the_one_that_ships_and_wants_nothing_else(built: Path) -> None:
    """One stylesheet beside the pages, the one in the package. It loads nothing: no import, no
    image, nothing from another host."""
    css = site.stylesheet()
    assert css == (built / "style.css").read_text(encoding="utf-8")
    assert not re.search(r"@import|url\(|https?://", css)


def test_the_styles_follow_the_reader_s_scheme_and_name_no_colour_of_their_own() -> None:
    """Light and dark each set every token, and a rule elsewhere takes its colour from a token:
    a colour written in a rule would not follow the scheme, and could not be read on it."""
    css = site.stylesheet()
    schemes = re.findall(r":root \{(.*?)\n\s*\}", css, flags=re.DOTALL)
    assert len(schemes) == 2
    light, dark = (set(re.findall(r"--[\w-]+", scheme)) for scheme in schemes)
    assert light - {"--mono"} == dark
    assert {"--page", "--ink", "--muted", "--passed", "--failed", "--none"} <= light
    rest = re.sub(r":root \{.*?\n\s*\}", "", css, flags=re.DOTALL)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", rest)


def test_the_styles_paint_every_outcome_once() -> None:
    """Each outcome has a colour of its own, in a cell of a case and in a cell of the matrix."""
    css = site.stylesheet()
    for outcome in Outcome:
        assert css.count(f"\n.o-{outcome.value} {{") == 1, outcome
        assert css.count(f"\n.g-{outcome.value} {{") == 1, outcome


def test_nothing_of_a_run_is_written_as_markup(tmp_path: Path) -> None:
    """What a run says is written as text. A failure that quotes markup comes out as what it
    says, and a control character, of which a page has no use, as U+FFFD."""
    quoted = samples.a_case(
        f"{samples.GEMINI}::test_two",
        outcome=samples.FAILED,
        title="A <b>title</b>",
        message="assert '<script>alert(1)</script>' == 1",
        detail="<pre>&\x00\x1b[m</pre>",
    )
    run = samples.a_run(
        target=model.Target(name="stuntllm", version="0.1.0", about="<b>the mock</b>"),
        environment={"python": "3.11</dd>", "system": "<img src=x onerror=1>"},
        cases=[samples.a_case(), quoted],
    )
    out = tmp_path / "site"
    site.build([run], out)
    for page in pages.pages(out):
        text = page.read_text(encoding="utf-8")
        root = pages.read(page)
        markup = [element for element in root.iter() if element.tag in ("script", "img", "b")]
        assert not markup, page
        assert "\x00" not in text
        assert "\x1b" not in text
        for element in root.iter("pre"):
            assert element.text == "<pre>&\ufffd\ufffd[m</pre>"
    for page in (out / "index.html", *out.rglob("runs/*.html")):
        text = page.read_text(encoding="utf-8")
        assert "<script>alert(1)</script>" not in text
        assert "<img" not in text
        assert "&lt;b&gt;the mock&lt;/b&gt;" in text, page
    for page in (out / "groups" / "gemini.html", out / "runs" / f"{samples.OWN}.html"):
        text = page.read_text(encoding="utf-8")
        for written in (
            "&lt;script&gt;alert(1)&lt;/script&gt;",
            "&lt;b&gt;title&lt;/b&gt;",
        ):
            assert written in text, (page, written)
    text = (out / "runs" / f"{samples.OWN}.html").read_text(encoding="utf-8")
    assert "&lt;pre&gt;&amp;\ufffd\ufffd[m&lt;/pre&gt;" in text
    run_page = (out / "runs" / f"{samples.OWN}.html").read_text(encoding="utf-8")
    assert "3.11&lt;/dd&gt;" in run_page
    assert "&lt;img src=x onerror=1&gt;" in run_page


def test_every_table_names_itself_its_columns_and_its_rows(built: Path) -> None:
    """A table is read by a screen reader from its caption, and from what each header is the
    header of: a column or a row. Each row has as many cells as the head."""
    for page in pages.pages(built):
        for element in pages.read(page).iter("table"):
            caption = element.find("caption")
            assert caption is not None, page
            assert pages.said(caption), page
            rows = [list(row) for row in element.iter("tr")]
            assert all(len(row) == len(rows[0]) for row in rows), page
            for head in rows[0]:
                assert (head.tag, head.get("scope")) == ("th", "col"), page
            for row in rows[1:]:
                [header] = [cell for cell in row if cell.tag == "th"]
                assert header.get("scope") == "row", page


def test_an_outcome_is_never_shown_by_its_colour_alone(built: Path) -> None:
    """A colour says how a case came out only beside a word. A cell of a case says the outcome
    itself. A cell of the matrix says what else came of the group, or, where all passed, says so
    by its count alone."""
    for page in pages.pages(built):
        for cell in pages.read(page).iter("td"):
            for kind in (cell.get("class") or "").split():
                if kind.startswith("o-") and kind != "o-none":
                    assert pages.said(cell).startswith(site.word(Outcome(kind[2:]))), (page, kind)
                if kind.startswith("g-") and Outcome(kind[2:]) is not Outcome.PASSED:
                    assert site.word(Outcome(kind[2:])) in pages.said(cell), (page, kind)


# --- the first page ---


def test_the_first_page_says_what_a_pass_means_and_how_to_read_a_cell(built: Path) -> None:
    """A reader who has none of the format in mind is told what a pass is a statement about, and
    every way a case can come out, in a word beside its colour."""
    page = built / "index.html"
    text = page.read_text(encoding="utf-8")
    root = pages.read(page)
    [legend] = pages.found(root, "p", **{"class": "legend"})
    assert pages.said(legend) == LEGEND
    for outcome in Outcome:
        assert f'<span class="o o-{outcome.value}">{site.word(outcome)}</span>' in text
    told = pages.said(root)
    assert (
        "No case talks to a real provider, so a pass is a statement about the target and the "
        "mock together, and none about a provider."
    ) in told
    assert "the mock itself, whose cases say how it behaves and nothing about a gateway" in told
    assert [pages.said(heading) for heading in root.iter("h2")] == ["Targets", "Groups", "History"]
    assert [section.get("id") for section in root.iter("section")] == [
        "targets",
        "groups",
        "history",
    ]
    assert pages.said(root.find("head/title")) == site.SITE


def test_the_targets_table_counts_how_each_latest_run_came_out(built: Path) -> None:
    """A row per target, with a count for each way a case can come out in its latest run. A
    count of nothing is shown as nothing, and muted: it is a fact about the run, and not a value
    that went missing."""
    [head, *rows] = table(built / "index.html", "targets")
    assert said(head) == ["Target", "Latest run", "Mock", *COUNTS, "Time"]
    assert [named(row[0]) for row in rows] == COLUMNS
    assert [pages.said(row[0][1]) for row in rows] == ["the LiteLLM proxy"] * 2 + [
        "the mock's own test suite"
    ]
    assert [said(row)[3:10] for row in rows] == [
        ["2", "1", "0", "0", "0", "0", "3"],
        ["1", "1", "0", "0", "1", "0", "0"],
        ["4", "0", "0", "0", "0", "0", "0"],
    ]
    assert [[cell.get("class") for cell in row[3:10]] for row in rows] == [
        ["n", "n", "n z", "n z", "n z", "n z", "n"],
        ["n", "n", "n z", "n z", "n", "n z", "n z"],
        ["n", "n z", "n z", "n z", "n z", "n z", "n z"],
    ]
    assert [pages.said(row[1][0]) for row in rows] == [OLD_AT, NEW_AT, OWN_AT]
    assert [pages.said(flag) for row in rows for flag in flags(row[1])] == ["incomplete"]
    assert [flag.get("title") for row in rows for flag in flags(row[1])] == [
        "3 cases never ran: exit status 2"
    ]
    assert [said(row)[-1] for row in rows] == ["9.0 s", "7.2 s", "42.0 s"]


def test_the_targets_table_leads_to_each_run_and_to_the_mock_that_answered_it(built: Path) -> None:
    """A target's row leads to the page of its latest run, and to the commit of the mock that
    answered it, at the repository the run names."""
    [_, *rows] = table(built / "index.html", "targets")
    for row, run in zip(rows, [samples.stopped(), samples.gateway(), samples.own()], strict=True):
        assert row[1][0].get("href") == f"runs/{run.id}.html"
        [commit] = list(row[2])
        assert commit.get("href") == f"{samples.REPOSITORY}/commit/{samples.COMMIT}"
        assert pages.said(commit) == samples.COMMIT[:7]


def test_the_matrix_says_of_each_group_how_it_came_out_for_each_target(built: Path) -> None:
    """A group is a row and a target a column. A cell is the passes out of the cases the latest
    run has in the group, what else came of them, and the colour of the worst of it."""
    [head, *rows] = table(built / "index.html", "matrix")
    assert pages.said(head[0]) == "Group"
    assert [named(cell) for cell in head[1:]] == COLUMNS
    assert [[pages.said(each) for each in cell[1:]] for cell in head[1:]] == [
        ["incomplete"],
        [],
        [],
    ]
    assert [pages.said(row[0]) for row in rows] == ["core", "gemini"]
    assert [row[0][0].get("href") for row in rows] == ["groups/core.html", "groups/gemini.html"]
    assert [said(row)[1:] for row in rows] == [
        ["1/3 2 not run", "0/1 1 unsupported", "2/2"],
        ["1/3 1 failed, 1 not run", "1/2 1 failed", "2/2"],
    ]
    assert [[cell.get("class") for cell in row[1:]] for row in rows] == [
        ["g g-not_run", "g g-unsupported", "g g-passed"],
        ["g g-failed", "g g-failed", "g g-passed"],
    ]


def test_the_history_lists_every_run_kept_the_newest_first(built: Path) -> None:
    """Every run of the bundle, the newest first, each with how it came out and a link to its
    page."""
    [head, *rows] = table(built / "index.html", "history")
    assert said(head) == ["Started", "Target", "Mock", *COUNTS, "Time"]
    assert [pages.said(row[0][0]) for row in rows] == [NEW_AT, OWN_AT, OLD_AT]
    assert [row[0][0].get("href") for row in rows] == [
        f"runs/{samples.NEW}.html",
        f"runs/{samples.OWN}.html",
        f"runs/{samples.OLD}.html",
    ]
    assert [said(row)[1] for row in rows] == ["litellm@1.77.4", "stuntllm@0.1.0", "litellm@1.75.5"]
    assert [said(row)[3:10] for row in rows] == [
        ["1", "1", "0", "0", "1", "0", "0"],
        ["4", "0", "0", "0", "0", "0", "0"],
        ["2", "1", "0", "0", "0", "0", "3"],
    ]
    assert [pages.said(flag) for row in rows for flag in flags(row[0])] == ["incomplete"]
    assert [said(row)[-1] for row in rows] == ["7.2 s", "42.0 s", "9.0 s"]


# --- a group's page ---


def test_a_group_page_shows_each_case_by_target_and_leads_to_why_it_did_not_pass(
    built: Path,
) -> None:
    """Every case of the group is a row, and a target a column. A cell says how the case came
    out in that target's latest run, and one that is not a pass says why in a line and leads to
    the reason, on the run's page. A case the run does not have says so too: it is not the same
    as one that did not run."""
    [head, *rows] = table(built / "groups" / "gemini.html", "cases by-target")
    assert [pages.said(head[0]), pages.said(head[1])] == ["Kind", "Case"]
    assert [named(cell) for cell in head[2:]] == COLUMNS
    assert [[pages.said(each) for each in cell[1:]] for cell in head[2:]] == [
        [f"{OLD_AT} incomplete"],
        [NEW_AT],
        [OWN_AT],
    ]
    assert [(row[0].tag, pages.said(row[0])) for row in rows] == [("td", "conformance")] * 3
    assert [(row[1].tag, row[1].get("scope")) for row in rows] == [("th", "row")] * 3
    assert [pages.said(row[1][0]) for row in rows] == ["test_one", "test_two", "test_three"]
    assert [[case_cell(cell) for cell in row[2:]] for row in rows] == [
        [("passed", None, None)] * 3,
        [
            ("failed", "assert 500 == 400", f"../runs/{samples.OLD}.html#c1"),
            ("failed", "assert 200 == 400", f"../runs/{samples.NEW}.html#c1"),
            ("passed", None, None),
        ],
        [
            ("not run", samples.INTERRUPTED, f"../runs/{samples.OLD}.html#c2"),
            ("— not in this run", None, None),
            ("— not in this run", None, None),
        ],
    ]
    assert [[cell.get("class") for cell in row[2:]] for row in rows] == [
        ["o o-passed"] * 3,
        ["o o-failed", "o o-failed", "o o-passed"],
        ["o o-not_run", "o o-none", "o o-none"],
    ]
    root = pages.read(built / "groups" / "gemini.html")
    assert not list(root.iter("details"))
    assert pages.said(root.find("head/title")) == f"gemini · {site.SITE}"


def test_a_group_page_leads_to_a_row_the_run_page_has(built: Path) -> None:
    """Where a cell of a group's page leads is a case of the run it came from, and that case is
    a row of the run's page with the `id` the link names, so that the reader lands on it."""
    [_, *rows] = table(built / "groups" / "gemini.html", "cases by-target")
    told = [
        cell.find("a").get("href") for row in rows for cell in row[2:] if cell.find("a") is not None
    ]
    assert told == [
        f"../runs/{samples.OLD}.html#c1",
        f"../runs/{samples.NEW}.html#c1",
        f"../runs/{samples.OLD}.html#c2",
    ]
    for href in told:
        page, _, at = href.partition("#")
        landed = pages.read(built / "groups" / page)
        assert at in [row.get("id") for row in landed.iter("tr")]


def test_a_group_names_a_case_by_its_test_and_links_to_where_it_is_written(built: Path) -> None:
    """A case is named by its test and by its file and line, and the two lead to the commit the
    run was made at, in the repository the run names."""
    [_, first, *_] = table(built / "groups" / "core.html", "cases by-target")
    name, where = list(first[1])
    assert pages.said(name) == "test_keeps"
    [link] = list(where)
    assert link.get("href") == f"{samples.REPOSITORY}/blob/{samples.COMMIT}/{samples.CORE}#L12"
    assert pages.said(link) == f"{samples.CORE}:12"


def test_a_name_is_written_in_the_parts_a_line_may_break_between(tmp_path: Path) -> None:
    """A test's name is one long word to a browser, which breaks it anywhere a line ends. It is
    written in parts, and a line breaks between them: each word of the name with the `_` that
    joins it to the next, and what the test was given, in brackets, as the last. What the parts
    say together is the name, as it was."""
    given = samples.a_case(f"{samples.GEMINI}::test_says[gemini-2.5-flash:generateContent]")
    plain = samples.a_case(f"{samples.GEMINI}::test_says_nothing_")
    out = tmp_path / "site"
    site.build([samples.a_run(cases=[given, plain])], out)
    [[_, *by_target]] = tables(out / "groups" / "gemini.html", "cases by-target")
    [first, *_] = tables(out / "runs" / f"{samples.OWN}.html", "cases")
    [_, *by_group] = first
    for rows in (by_target, by_group):
        for row, parts in zip(
            rows,
            (
                ["test_", "says", "[gemini-2.5-flash:generateContent]"],
                ["test_", "says_", "nothing_"],
            ),
            strict=True,
        ):
            [name, _] = list(row[1])
            assert name.get("class") == "name"
            assert [(part.tag, part.get("class"), part.text) for part in name] == [
                ("span", "part", part) for part in parts
            ]
            assert pages.said(name) == "".join(parts)


def test_a_case_with_no_path_is_named_by_its_id_and_not_linked(tmp_path: Path) -> None:
    """A harness may say nothing of where a case is written: it is still named, by its id, and
    linked nowhere. Nor is a case linked where the run does not say what commit it ran at."""
    bare = samples.a_case("case://one", path=None, line=None)
    out = tmp_path / "bare"
    site.build([samples.a_run(cases=[bare])], out)
    [_, row] = table(out / "groups" / "gemini.html", "cases by-target")
    assert [pages.said(each) for each in row[1]] == ["case://one", "case://one"]
    assert not list(row[1][1])

    out = tmp_path / "no-commit"
    site.build([samples.a_run(mock=model.Mock(version="0.1.0"))], out)
    [_, row] = table(out / "groups" / "gemini.html", "cases by-target")
    assert [pages.said(each) for each in row[1]] == ["test_one", f"{samples.GEMINI}:12"]
    assert not list(row[1][1])
    [_, column] = table(out / "index.html", "targets")
    assert (pages.said(column[2]), len(column[2])) == ("0.1.0", 0)


def test_a_group_whose_name_is_not_a_file_name_gets_a_page_under_a_digest(tmp_path: Path) -> None:
    """A group is named by whoever writes the run. A name a file cannot have, with a space or a
    slash in it, is written under a digest of itself: the page stays inside the site, and is
    reached by its link all the same."""
    spaced = samples.a_case("x.py::test_one", group="openai compatible")
    dashed = samples.a_case("y.py::test_one", group="openai-compatible")
    outside = samples.a_case("z.py::test_one", group="../../up")
    out = tmp_path / "site"
    made = site.build([samples.a_run(cases=[spaced, dashed, outside])], out)
    assert made.groups == 3
    digests = sorted(
        hashlib.sha256(name.encode()).hexdigest()[:12] for name in ("../../up", "openai compatible")
    )
    assert sorted(path.name for path in (out / "groups").iterdir()) == [
        f"{digests[0]}.html",
        f"{digests[1]}.html",
        "openai-compatible.html",
    ]
    assert not (tmp_path / "up.html").exists()
    assert sorted(path.name for path in out.iterdir()) == [
        "data",
        "groups",
        "index.html",
        "runs",
        "style.css",
    ]
    [_, *rows] = table(out / "index.html", "matrix")
    assert [pages.said(row[0]) for row in rows] == [
        "../../up",
        "openai compatible",
        "openai-compatible",
    ]
    for row in rows:
        [link] = list(row[0])
        address = link.get("href")
        assert address is not None
        page = out / address
        assert page.parent == out / "groups"
        assert page.is_file()
        [heading] = pages.found(pages.read(page), "h1")
        assert pages.said(heading) == pages.said(row[0])


# --- a run's page ---


def test_a_run_page_says_how_the_run_was_made(built: Path) -> None:
    """What a run says of itself, each fact under its name: how its cases came out, whether it
    ran whole, the mock that answered, what it ran on, and what made it."""
    root = pages.read(built / "runs" / f"{samples.NEW}.html")
    told = facts(root)
    assert list(told) == ["Came out", "Run", "Mock", "Ran on", "Made by", "Groups"]
    assert pages.said(told["Came out"]) == "1 passed, 1 failed, 1 unsupported"
    assert pages.said(told["Run"]) == "complete, exit status 1"
    assert pages.said(told["Mock"]) == f"0.1.0, {samples.COMMIT[:7]}"
    assert told["Mock"][0].get("href") == f"{samples.REPOSITORY}/commit/{samples.COMMIT}"
    assert pages.said(told["Ran on"]) == "python 3.11.16 · system Linux"
    assert (pages.said(told["Made by"]), told["Made by"][0].get("href")) == (
        "its workflow run",
        samples.RUN_URL,
    )
    assert [link.get("href") for link in told["Groups"]] == ["#g-gemini", "#g-core"]
    [heading] = pages.found(root, "h1")
    assert (heading.text, [pages.said(each) for each in heading]) == (
        "litellm",
        ["1.77.4", "the LiteLLM proxy"],
    )
    [lead] = pages.found(root, "p", **{"class": "lead"})
    assert pages.said(lead) == f"A run that started {NEW_AT} and took 7.2 s."
    assert [element.get("id") for element in root.iter("h2")] == ["g-gemini", "g-core", None]
    assert pages.said(root.find("head/title")) == f"litellm@1.77.4, {NEW_AT} · {site.SITE}"


def test_a_run_made_outside_a_workflow_says_it_has_no_page_of_its_own(built: Path) -> None:
    """A run that was made on a machine has no page to lead to, and the fact says so rather than
    saying nothing. A run of one group does not list its groups: the page has only that one."""
    told = facts(pages.read(built / "runs" / f"{samples.OWN}.html"))
    assert (pages.said(told["Made by"]), len(told["Made by"])) == ("no page of its own", 0)
    assert "Groups" in told
    out = built.parent / "one-group"
    site.build([samples.a_run()], out)
    told = facts(pages.read(out / "runs" / f"{samples.OWN}.html"))
    assert list(told) == ["Came out", "Run", "Mock", "Ran on", "Made by"]
    assert pages.said(told["Made by"]) == "no page of its own"


def test_a_run_that_did_not_finish_says_which_cases_never_ran(built: Path) -> None:
    """An incomplete run is marked as one where it is named, and its page says how many of its
    cases never ran. Each of them says why, in its row."""
    page = built / "runs" / f"{samples.OLD}.html"
    told = facts(pages.read(page))
    assert pages.said(told["Came out"]) == "2 passed, 1 failed, 3 not run"
    assert pages.said(told["Run"]) == "incomplete: 3 cases never ran, exit status 2"
    [flag] = list(told["Run"])
    assert (pages.said(flag), flag.get("class")) == ("incomplete", "flag")
    *groups, _ = tables(page, "cases")
    left = [row for group in groups for row in group[1:] if said(row)[-1].startswith("not run")]
    assert [pages.said(row[1][0]) for row in left] == ["test_three", "test_drops", "test_keeps_not"]
    for row in left:
        assert samples.INTERRUPTED in said(row)[-1]


def test_a_run_page_lists_its_slowest_cases(built: Path) -> None:
    """The cases that took longest, the longest first."""
    *_, slowest = tables(built / "runs" / f"{samples.OLD}.html", "cases")
    [head, *rows] = slowest
    assert said(head) == ["Case", "Took"]
    assert [(pages.said(row[0][0]), said(row)[1]) for row in rows] == [
        ("test_two", "4.3 s"),
        ("test_one", "300 ms"),
        ("test_keeps", "12 ms"),
        ("test_three", "0 ms"),
        ("test_drops", "0 ms"),
        ("test_keeps_not", "0 ms"),
    ]


def test_ten_cases_at_the_most_are_listed_as_the_slowest(tmp_path: Path) -> None:
    cases = [
        samples.a_case(f"{samples.GEMINI}::test_{number}", duration=float(number))
        for number in range(12)
    ]
    out = tmp_path / "site"
    site.build([samples.a_run(cases=cases)], out)
    *_, slowest = tables(out / "runs" / f"{samples.OWN}.html", "cases")
    [_, *rows] = slowest
    assert len(rows) == site.SLOWEST == 10
    assert [said(row)[1] for row in rows] == [f"{number}.0 s" for number in range(11, 1, -1)]


# --- what is kept ---


def test_a_target_keeps_its_newest_runs_and_the_older_ones_are_left_out(tmp_path: Path) -> None:
    """A bundle does not grow for ever: a build keeps the newest runs of a target, and says how
    many it left out."""
    runs = samples.history(5)
    made = site.build(runs, tmp_path / "kept", keep=3)
    assert (made.targets, made.groups, made.pages, made.runs, made.dropped) == (1, 2, 6, 3, 2)
    assert str(made).endswith("3 runs kept, 2 runs left out as the oldest")
    newest = runs[-1:-4:-1]
    written = sorted(path.name for path in (tmp_path / "kept" / "runs").iterdir())
    assert written == sorted(f"{run.id}.html" for run in newest)
    assert model.read(tmp_path / "kept" / "data" / "runs.json") == newest
    [_, *rows] = table(tmp_path / "kept" / "index.html", "history")
    assert [pages.said(row[0][0]) for row in rows] == [
        "2026-12-13 12:06 UTC",
        "2026-12-13 11:06 UTC",
        "2026-12-13 10:06 UTC",
    ]


def test_a_build_builds_on_what_the_one_before_it_published(tmp_path: Path) -> None:
    """The bundle of a site is what the next build reads beside its own run, so that a run stays
    in the history until a newer one of its target pushes it out of it."""
    first, second, third = samples.history(3)
    site.build([first], tmp_path / "one", keep=2)
    published = model.read(tmp_path / "one" / "data" / "runs.json")
    site.build([*published, second], tmp_path / "two", keep=2)
    published = model.read(tmp_path / "two" / "data" / "runs.json")
    site.build([*published, third], tmp_path / "three", keep=2)
    assert model.read(tmp_path / "three" / "data" / "runs.json") == [third, second]
    [_, *rows] = table(tmp_path / "three" / "index.html", "history")
    assert [pages.said(row[0][0]) for row in rows] == [
        "2026-12-13 12:06 UTC",
        "2026-12-13 11:06 UTC",
    ]


def test_targets_are_in_order_by_name_and_by_version(tmp_path: Path) -> None:
    """A name before another by its letters, and within one the versions as numbers: `1.10` is
    after `1.9`."""
    runs = [
        samples.a_run(
            f"{name}-{version}-20261211T060609Z",
            target=model.Target(name=name, version=version),
        )
        for name, version in [("beta", "1.10"), ("alpha", "2"), ("beta", "1.9")]
    ]
    out = tmp_path / "site"
    site.build(runs, out)
    [_, *rows] = table(out / "index.html", "targets")
    assert [named(row[0]) for row in rows] == ["alpha@2", "beta@1.9", "beta@1.10"]


def test_a_run_with_no_case_is_a_column_that_says_it_had_none(tmp_path: Path) -> None:
    """A session that collected nothing is a run too. Its column has no case to show, and says
    so in each cell; the run before it stays in the history."""
    morning = datetime(2026, 12, 12, 6, 6, 9, tzinfo=UTC)
    empty = samples.a_run(
        "stuntllm-0.1.0-20261212T060609Z",
        started_at=morning,
        finished_at=morning + timedelta(seconds=3),
        cases=[],
        complete=False,
        exit_status=5,
    )
    made = site.build([*samples.cast(), empty], tmp_path / "with")
    assert (made.targets, made.groups, made.pages, made.runs) == (3, 2, 7, 4)
    [head, *rows] = table(tmp_path / "with" / "index.html", "matrix")
    assert [named(cell) for cell in head[1:]] == COLUMNS
    assert [pages.said(cell) for cell in rows[0][1:]] == [
        "1/3 2 not run",
        "0/1 1 unsupported",
        "— not in this run",
    ]
    [_, *columns] = table(tmp_path / "with" / "index.html", "targets")
    [column] = [row for row in columns if named(row[0]) == "stuntllm@0.1.0"]
    assert said(column)[3:10] == ["0"] * 7
    assert pages.said(column[1][0]) == "2026-12-12 06:06 UTC"
    [flag] = flags(column[1])
    assert flag.get("title") == "the run did not finish whole: exit status 5"
    told = facts(pages.read(tmp_path / "with" / "runs" / f"{empty.id}.html"))
    assert (pages.said(told["Came out"]), pages.said(told["Run"])) == (
        "no case",
        "incomplete: the run did not finish whole, exit status 5",
    )

    alone = site.build([empty], tmp_path / "alone")
    assert (alone.targets, alone.groups, alone.pages) == (1, 0, 2)
    assert "No latest run has a case, so there is no group to show." in pages.said(
        pages.read(tmp_path / "alone" / "index.html")
    )


# --- what is refused ---


def refused(out: Path, runs: list[Run], **given: int) -> str:
    """The problem a build is refused with, when it is tried."""
    with pytest.raises(ResultsError) as raised:
        site.build(runs, out, **given)
    return f"{raised.value.path}: {raised.value.problem}"


def test_nothing_is_written_when_a_build_is_refused(tmp_path: Path) -> None:
    """Every page is made before the first is written, so a run the site cannot show leaves the
    folder as it was."""
    out = tmp_path / "site"
    run = samples.a_run()
    twice = samples.a_run(exit_status=1)
    same_name = [
        samples.a_case("own.py::test_one", group="Core"),
        samples.a_case("other.py::test_one", group="core"),
    ]
    assert refused(out, []) == "runs: there is no run to build the site from"
    assert refused(out, [run], keep=0) == "keep: expected 1 or more"
    assert refused(out, [run, twice]) == f"{run.id}: two different runs share this id"
    assert refused(out, [samples.a_run(cases=same_name)]) == (
        "core: is called the same as Core in a file of the site"
    )
    assert not out.exists()


def test_a_folder_that_holds_something_is_left_as_it_is(tmp_path: Path) -> None:
    """The site is published as it stands: a page left in its folder by an earlier build would be
    published with the new ones, so the folder has to be new or empty."""
    out = tmp_path / "site"
    out.mkdir()
    (out / "index.html").write_text("an earlier site", encoding="utf-8")
    told = refused(out, samples.cast())
    assert told == f"{out}: is not an empty folder: an earlier site is in it"
    assert "is not an empty folder" in refused(out / "index.html", samples.cast())
    assert [path.name for path in out.iterdir()] == ["index.html"]
    assert (out / "index.html").read_text(encoding="utf-8") == "an earlier site"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert site.build(samples.cast(), empty).pages == 6


# --- ways of writing things ---


@pytest.mark.parametrize(
    ("seconds", "told"),
    [
        (0, "0 ms"),
        (0.0125, "12 ms"),
        (0.999, "999 ms"),
        (1, "1.0 s"),
        (59.949, "59.9 s"),
        (59.95, "1 m 00 s"),
        (61.2, "1 m 01 s"),
        (3599.6, "1 h 00 m"),
        (3600 * 25 + 125, "25 h 02 m"),
    ],
)
def test_a_duration_is_written_in_the_one_unit_that_fits_it(seconds: float, told: str) -> None:
    """Milliseconds under a second, then seconds, then minutes and seconds, then hours and
    minutes: one unit in a value, and never a mixed pair."""
    assert site.duration(seconds) == told


def test_a_time_is_written_to_the_minute_in_utc() -> None:
    """To the minute, and with the zone named: the pages are read from anywhere."""
    assert site.when(samples.STARTED) == OWN_AT
    assert site.when(datetime(2026, 12, 11, 14, 6, 9, tzinfo=UTC)) == "2026-12-11 14:06 UTC"


def test_a_number_of_things_is_written_with_its_noun() -> None:
    assert site._many(1, "target") == "1 target"
    assert site._many(3, "target") == "3 targets"


def test_a_coverage_table_gets_a_page_of_its_own(tmp_path: Path) -> None:
    table = coverage.build(
        observations=[coverage.Observation(protocol="openai_chat", operation="chat", sdk="openai")]
    )
    out = tmp_path / "site"
    site.build(samples.cast(), out, table=table)
    assert (out / "coverage.html").exists()
    assert 'href="coverage.html"' in (out / "index.html").read_text(encoding="utf-8")
    assert coverage.read(out / "data" / "coverage.json") == table
    text = (out / "coverage.html").read_text(encoding="utf-8")
    assert "openai_chat" in text
    assert "not measured" not in text
    for page in pages.pages(out):
        pages.read(page)


def test_a_table_that_saw_no_run_does_not_say_nothing_tested_it(tmp_path: Path) -> None:
    out = tmp_path / "site"
    site.build(samples.cast(), out, table=coverage.build())
    assert "not measured" in (out / "coverage.html").read_text(encoding="utf-8")


def test_a_spec_diff_gets_a_page_and_is_kept_for_the_next_build(tmp_path: Path) -> None:
    diff = drift.Report(
        checked_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC),
        revisions={"openai": "1.0"},
        findings=[
            drift.Finding(vendor="openai", kind="spec-lacks", operation="/v1/x", name="new_one"),
            drift.Finding(
                vendor="openai", kind="spec-lacks", operation="/v1/x", name="old", known="why"
            ),
        ],
    )
    out = tmp_path / "site"
    site.build(samples.cast(), out, diff=diff)
    text = (out / "drift.html").read_text(encoding="utf-8")
    assert "1 new difference, 1 known" in text
    assert "new_one" in text
    assert drift.read(out / "data" / "spec-drift.json") == diff
    assert 'href="drift.html"' in (out / "index.html").read_text(encoding="utf-8")
    for page in pages.pages(out):
        pages.read(page)
