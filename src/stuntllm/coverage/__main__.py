"""Write the coverage table as JSON.

    python -m stuntllm.coverage [--observed FILE_OR_DIR ...] [--samples DIR] [--out coverage.json]

`--observed` adds what test runs saw (`stuntllm.coverage.pytest_plugin`): which SDK parsed
each operation and which targets reached it. `--samples` (or `STUNTLLM_SAMPLES`) counts the
recorded samples of a private directory; the table holds their number and nothing of them.
Without `--out` the table is printed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from stuntllm import coverage
from stuntllm.probes import corpus


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m stuntllm.coverage", description="Write the coverage table as JSON."
    )
    parser.add_argument("--observed", metavar="PATH", type=Path, nargs="+", default=[])
    parser.add_argument("--samples", metavar="DIR", type=Path)
    parser.add_argument("--out", metavar="FILE", type=Path)
    args = parser.parse_args(argv)
    try:
        seen = [one for path in args.observed for one in coverage.read_observations(path)]
        table = coverage.build(observations=seen, samples=corpus.given(args.samples))
    except (coverage.CoverageError, corpus.SamplesError) as error:
        print(f"stuntllm coverage: {error}", file=sys.stderr)
        return 2
    if args.out is None:
        print(table.model_dump_json(indent=1))
    else:
        coverage.save(table, args.out)
        counts = ", ".join(f"{name} {count}" for name, count in table.summary().items())
        print(f"stuntllm coverage: {counts}; the table is in {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
