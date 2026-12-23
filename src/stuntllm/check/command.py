"""`stuntllm check`: send a protocol's probes to a server and say how each came out.

The key is read from an environment variable, `STUNTLLM_CHECK_API_KEY` unless `--api-key-env`
names another. No vendor's usual variable is read by default, so that a vendor's key is not
sent to whatever `--base-url` names.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from stuntllm import check
from stuntllm.check import report
from stuntllm.probes import corpus
from stuntllm.results import model
from stuntllm.results.pytest_plugin import target as parse_target

KEY = "STUNTLLM_CHECK_API_KEY"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stuntllm check",
        description="Check that a server speaks OpenAI's or Anthropic's protocol.",
        epilog="Exits with 1 when a probe fails, and 2 when the check cannot run. "
        "A real server bills for the requests.",
    )
    parser.add_argument("--protocol", required=True, choices=sorted(check.PROTOCOLS))
    parser.add_argument(
        "--base-url",
        required=True,
        help="as the vendor's SDK takes it: with /v1 for openai_*, without for anthropic_*",
    )
    parser.add_argument(
        "--model", required=True, help="the model asked, and the one a model list retrieves"
    )
    parser.add_argument(
        "--api-key-env",
        metavar="NAME",
        default=KEY,
        help=f"the environment variable that holds the key (default: {KEY})",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds per probe")
    parser.add_argument("--out", metavar="DIR", type=Path, help="write the run for the site")
    parser.add_argument("--target", metavar="NAME@VERSION", help="what the run says was checked")
    parser.add_argument(
        "--samples",
        metavar="DIR",
        type=Path,
        help=f"recorded samples to hold the answers to (default: ${corpus.ENVIRONMENT})",
    )
    parser.add_argument(
        "--save", metavar="DIR", type=Path, help="write the passing answers as recorded samples"
    )
    parser.add_argument(
        "--keep-messages",
        action="store_true",
        help="with --save, keep error messages; read them before sharing the file",
    )
    parser.add_argument(
        "--redact",
        metavar="TEXT",
        action="append",
        default=[],
        help="with --save, a name to take out wherever it stands; may be given more than once",
    )
    parser.add_argument(
        "--directives",
        action="store_true",
        help="the server is a stuntllm: send each probe's directive, so that it answers in kind",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = datetime.now(UTC)
    try:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise check.CheckError(f"{args.api_key_env} is not set: it holds the server's key")
        target = parse_target(args.target or f"check-{args.protocol}@unversioned")
        send = check.sender(
            args.protocol,
            args.base_url,
            args.model,
            key,
            timeout=args.timeout,
            directives=args.directives,
        )
        samples = corpus.given(args.samples)
        results = check.run(args.protocol, send, samples)
        for result in results:
            line = f"{result.verdict:12} {result.probe.level:11} {result.probe.name}"
            print(line)
            for problem in result.problems:
                print(f"{'':24}{problem}")
            for note in result.notes:
                print(f"{'':24}note: {note}")
        used = sum(result.recorded for result in results)
        against = f"and {used} recorded samples" if used else "no recorded sample"
        print(
            f"stuntllm check {args.protocol}: {report.summary(results)}; "
            + (
                f"compared with the documented samples, {against}"
                if check.PROTOCOLS[args.protocol].document
                else f"the package has no documented sample of it, and {against}"
            )
        )
        if args.out:
            run = report.run_of(
                args.protocol,
                results,
                target=target,
                started_at=started,
                finished_at=datetime.now(UTC),
            )
            model.save(run, args.out / f"{run.id}.json")
        if args.save:
            path = report.save_samples(
                args.save,
                args.protocol,
                results,
                model_id=args.model,
                date=started,
                messages=args.keep_messages,
                names=args.redact,
            )
            print(f"stuntllm check: the recorded samples are in {path}")
    except (check.CheckError, corpus.SamplesError, ValueError) as error:
        print(f"stuntllm check: {error}", file=sys.stderr)
        return 2
    return int(any(result.verdict is check.Verdict.FAIL for result in results))
