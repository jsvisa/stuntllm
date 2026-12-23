"""The target runner: the compatibility matrix's columns, one run per target and version.

`--target` names what is run: `litellm` (the default), `langchain`, or one of the programs in
`targets/` (see `targets.py`). `targets` lists them all.

    python tools/litellm_matrix.py targets
    python tools/litellm_matrix.py run --out runs --target openai-node

A client is run only where it can reach the mock and nothing else: see `guard.py`. LangChain
and LiteLLM are pytest suites, which the suite's own socket guard keeps on loopback.

LiteLLM is the target with a matrix of versions.

The suite under `src/stuntllm/tests/test_litellm_*.py` pins, per provider, what the
gateway sends upstream and what the client gets back. Run once per version, each run is
one column of the compatibility matrix, named by the results plugin's target:

    python tools/litellm_matrix.py run --out runs --site site

Versions come from PyPI. The default selection is the LTS line plus the newest stable
lines of LiteLLM's support window (the last four lines, per LiteLLM's release policy),
each at its newest patch:

    python tools/litellm_matrix.py versions          # the selection, printed
    python tools/litellm_matrix.py run --out runs --versions 1.108.30,1.113.2
    python tools/litellm_matrix.py run --out runs --extra 1.105.7   # a line out of support

Each version is one `uv run --with litellm==VERSION` of the suite, so every version gets
its own resolved environment and nothing of the checkout's own env leaks into the run.
The exit status is 0 when every case of every version passed, 1 when any failed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import targets

PYPI = "https://pypi.org/pypi/litellm/json"
"""LiteLLM's release list: every published version with its files."""

LTS_LINE = "1.108"
"""The LTS line LiteLLM piloted from 2026-11-04; the pilot runs to the end of 2026-12.
A later LTS line takes this place by `--lts-line`."""

WINDOW = 4
"""LiteLLM supports the last four stable lines with patches; the matrix keeps that
window beside the LTS line, so the columns a user might be on are all there."""

SUPPORT_WINDOW = 4
"""LiteLLM's documented support window: the last four stable lines."""

SUITE = tuple(
    Path("src/stuntllm/tests") / name
    for name in (
        "test_litellm_openai.py",
        "test_litellm_anthropic.py",
        "test_litellm_bedrock.py",
        "test_litellm_gemini_azure.py",
        "test_litellm_proxy.py",
    )
)
"""The compatibility suite's files, in the order the site's groups list them.

The proxy file stands a real `litellm[proxy]` process up per version, so a version's first
run also installs its proxy venv; the ceiling below is for that, not for the suite itself.
"""

PER_VERSION_SECONDS = 1200
"""One version's ceiling: the suite is seconds, but the version's first run also installs
its `litellm[proxy]` venv for the proxy cases, which is minutes on a cold runner."""


@dataclass(frozen=True)
class Selection:
    """The versions a matrix run tests, each with where it came from."""

    versions: list[str]

    def __str__(self) -> str:
        return ", ".join(self.versions)


def stable_versions() -> list[str]:
    """Every stable LiteLLM version on PyPI: three numeric parts, no pre or dev suffix."""
    with urllib.request.urlopen(PYPI, timeout=30) as answer:
        releases = json.load(answer)["releases"]
    versions = []
    for version in releases:
        parts = version.split(".")
        if len(parts) == 3 and all(part.isdigit() for part in parts):
            versions.append(version)
    return sorted(versions, key=lambda v: tuple(int(p) for p in v.split(".")))


def latest_of_each_line(versions: list[str]) -> dict[str, str]:
    """The newest patch of each stable line, as `line -> version`."""
    newest: dict[str, str] = {}
    for version in versions:
        line, _, patch = version.rpartition(".")
        known = newest.get(line)
        if known is None or int(patch) > int(known.rpartition(".")[2]):
            newest[line] = version
    return newest


def select(
    *,
    lines: int = SUPPORT_WINDOW,
    lts_line: str | None = LTS_LINE,
    extra: list[str] = (),
    given: list[str] | None = None,
) -> Selection:
    """The versions to test: the newest patch of the LTS line and of the newest `lines`
    stable lines, plus every extra named. `--versions` replaces the whole selection."""
    if given:
        return Selection(versions=list(dict.fromkeys(given)))
    newest = latest_of_each_line(stable_versions())
    chosen_lines = sorted(newest, key=lambda line: tuple(int(p) for p in line.split(".")))
    keep = set(chosen_lines[-lines:])
    if lts_line:
        if lts_line in newest:
            keep.add(lts_line)
        else:
            print(
                f"warning: no LTS line {lts_line} on PyPI; the matrix keeps the window only",
                file=sys.stderr,
            )
    versions = [
        newest[line]
        for line in sorted(keep, key=lambda name: tuple(int(part) for part in name.split(".")))
    ]
    versions.extend(extra)
    return Selection(versions=list(dict.fromkeys(versions)))


LANGCHAIN_VERSION = "from importlib.metadata import version; print(version('langchain-core'))"


def run_langchain(results: Path, coverage: Path | None = None) -> bool:
    """The LangChain suite at the locked versions, its group synced for the run."""
    uv = ["uv", "run", "--group", "langchain"]
    version = subprocess.run(
        [*uv, "python", "-c", LANGCHAIN_VERSION],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    command = [
        *uv,
        "pytest",
        "-q",
        "-p",
        "stuntllm.results.pytest_plugin",
        f"--stuntllm-results={results}",
        f"--stuntllm-target=langchain@{version}",
        "--stuntllm-target-about=LangChain's chat models; the version is langchain-core's",
        "src/stuntllm/tests/test_langchain.py",
    ]
    if coverage is not None:
        command += [
            "-p",
            "stuntllm.coverage.pytest_plugin",
            f"--stuntllm-coverage={coverage / f'langchain-{version}.json'}",
        ]
    return subprocess.run(command, timeout=PER_VERSION_SECONDS, check=False).returncode == 0


def run_one(version: str, results: Path, coverage: Path | None = None) -> bool:
    """The suite against one LiteLLM version, its run written beside the others."""
    command = [
        "uv",
        "run",
        "--with",
        f"litellm=={version}",
        "pytest",
        "-q",
        "-p",
        "stuntllm.results.pytest_plugin",
        f"--stuntllm-results={results}",
        f"--stuntllm-target=litellm@{version}",
        *SUITE,
    ]
    if coverage is not None:
        # What this version reached of each operation, for the site's coverage table.
        command += [
            "-p",
            "stuntllm.coverage.pytest_plugin",
            f"--stuntllm-coverage={coverage / f'litellm-{version}.json'}",
        ]
    print(f"== litellm {version} ==")
    finished = subprocess.run(command, timeout=PER_VERSION_SECONDS, check=False)
    return finished.returncode == 0


ALL_TARGETS = ("litellm", "langchain", *targets.PROGRAMS)


def run_other(given: argparse.Namespace) -> int:
    """A target that has no matrix of versions: what is locked or installed is what runs."""
    results: Path = given.out
    results.mkdir(parents=True, exist_ok=True)
    if given.coverage is not None:
        given.coverage.mkdir(parents=True, exist_ok=True)
    if given.target == "langchain":
        passed = run_langchain(results, given.coverage)
    else:
        passed = targets.run_program(given.target, results, given.coverage)
    if given.site:
        build_site(results, given.site)
    return 0 if passed else 1


def build_site(results: Path, site: Path) -> None:
    if site.exists():
        # the site is a derived artifact, wholly determined by the runs: a rebuild starts
        # from nothing
        shutil.rmtree(site)
    command = ["uv", "run", "python", "-m", "stuntllm.results", "site", str(results)]
    subprocess.run([*command, "--out", str(site)], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/litellm_matrix.py",
        description="Run a target of the compatibility matrix against the mock.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    listed = commands.add_parser("versions", help="print the selection and exit")
    listed.add_argument("--lines", type=int, default=SUPPORT_WINDOW, help="stable lines kept")
    listed.add_argument("--lts-line", default=LTS_LINE, help="the LTS line, or empty for none")
    listed.add_argument("--extra", action="append", default=[], help="a version added as is")

    commands.add_parser("targets", help="print the targets and exit")

    matrix = commands.add_parser("run", help="run a target; LiteLLM once per selected version")
    matrix.add_argument("--target", default="litellm", choices=ALL_TARGETS)
    matrix.add_argument("--out", type=Path, required=True, help="folder the runs are written to")
    matrix.add_argument("--site", type=Path, help="also build the results site here")
    matrix.add_argument("--coverage", type=Path, help="folder for what each version reached")
    matrix.add_argument("--lines", type=int, default=SUPPORT_WINDOW, help="stable lines kept")
    matrix.add_argument("--lts-line", default=LTS_LINE, help="the LTS line, or empty for none")
    matrix.add_argument("--extra", action="append", default=[], help="a version added as is")
    matrix.add_argument("--versions", help="the whole selection, comma-separated")

    given = parser.parse_args(argv)
    if given.command == "targets":
        print("\n".join(ALL_TARGETS))
        return 0
    if given.command == "run" and given.target != "litellm":
        return run_other(given)
    selection = select(
        lines=given.lines,
        lts_line=given.lts_line or None,
        extra=given.extra,
        given=given.versions.split(",") if getattr(given, "versions", None) else None,
    )
    if given.command == "versions":
        print(selection)
        return 0

    results: Path = given.out
    results.mkdir(parents=True, exist_ok=True)
    failed = [
        version for version in selection.versions if not run_one(version, results, given.coverage)
    ]

    if given.site:
        build_site(results, given.site)

    if failed:
        print(f"failed on: {', '.join(failed)}")
        return 1
    print(f"{len(selection.versions)} versions ran clean: {selection}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
