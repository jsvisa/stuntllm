"""The command that builds the results site.

    python -m stuntllm.results site RUNS... --out DIR [--keep N] [--coverage FILE] [--drift FILE]

Each RUNS is a run written by the results plugin, a bundle of runs that a site published, or a
folder of either. The site is written to DIR, which has to be new or empty, and the newest `N`
runs of a target are kept in it. `--coverage` is the coverage table (`python -m
stuntllm.coverage`), and `--drift` the report of the spec diff (`tools/spec_drift.py`); the
site then has a page for each.

The exit status is 2 when a run could not be read, or the folder is not empty, as it is for a
file the `stuntllm` command cannot use.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from stuntllm import coverage
from stuntllm.results import drift, model, site


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stuntllm.results",
        description="Build the site that shows how test runs came out against the mock.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    build = commands.add_parser(
        "site",
        help="write the site from runs",
        description="Write the site from runs: a run file, a bundle, or a folder of either.",
    )
    build.add_argument(
        "runs",
        nargs="+",
        metavar="RUNS",
        type=Path,
        help="a run file, a bundle of runs, or a folder of either",
    )
    build.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        required=True,
        help="where the site is written: a new folder, or an empty one",
    )
    build.add_argument(
        "--keep",
        metavar="N",
        type=int,
        default=site.KEEP,
        help=f"how many runs of a target to keep, the newest (default: {site.KEEP})",
    )
    build.add_argument(
        "--coverage",
        metavar="FILE",
        type=Path,
        help="the coverage table, as `python -m stuntllm.coverage` writes it",
    )
    build.add_argument(
        "--drift",
        metavar="FILE",
        type=Path,
        help="the report of the spec diff, as `tools/spec_drift.py --out` writes it",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        runs = [run for path in args.runs for run in model.read(path)]
        table = None if args.coverage is None else coverage.read(args.coverage)
        diff = None if args.drift is None else drift.read(args.drift)
        built = site.build(runs, args.out, keep=args.keep, table=table, diff=diff)
    except model.ResultsError as error:
        print(f"stuntllm results: {error.path}: {error.problem}", file=sys.stderr)
        return 2
    except coverage.CoverageError as error:
        print(f"stuntllm results: {error}", file=sys.stderr)
        return 2
    print(f"stuntllm results: {built}; the site is in {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
