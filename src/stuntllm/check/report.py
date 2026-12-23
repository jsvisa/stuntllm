"""What a check writes: a run for the results site, and the answers as recorded samples."""

from __future__ import annotations

import json
import platform
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from stuntllm import __version__
from stuntllm.check import PROBE_SET, PROTOCOLS, Result, Verdict, sanitize, sdk_of
from stuntllm.probes import corpus
from stuntllm.results import model
from stuntllm.results.pytest_plugin import run_id

OUTCOMES = {
    Verdict.PASS: model.Outcome.PASSED,
    Verdict.FAIL: model.Outcome.FAILED,
    Verdict.LOOSER: model.Outcome.LOOSER,
    Verdict.UNSUPPORTED: model.Outcome.UNSUPPORTED,
}
RECORDED_DIFFERS = "differs from the recorded sample"


def summary(results: Sequence[Result]) -> str:
    counts = Counter(result.verdict for result in results)
    return ", ".join(f"{counts[verdict]} {verdict.value}" for verdict in Verdict)


def run_of(
    protocol: str,
    results: Sequence[Result],
    *,
    target: tuple[str, str],
    started_at: datetime,
    finished_at: datetime,
) -> model.Run:
    """The check as a run of the results format. Nothing the server said is in it, since the
    file may be published: a case says in this package's words what did not hold."""
    name, at = target
    recorded = sum(result.recorded for result in results)
    documented = "documented samples" if PROTOCOLS[protocol].document else "the SDK's models"
    compared = f"{documented} and {recorded} recorded" if recorded else documented
    cases = []
    for result in results:
        problems = [
            RECORDED_DIFFERS if problem.startswith(RECORDED_DIFFERS) else problem
            for problem in result.problems
        ]
        cases.append(
            model.Case(
                id=f"check/{protocol}/{result.probe.level}/{result.probe.name}",
                group=f"check {protocol}",
                kind=result.probe.level.value,
                name=result.probe.name,
                outcome=OUTCOMES[result.verdict],
                duration=result.duration,
                message="; ".join(problems) or None,
            )
        )
    return model.Run(
        id=run_id(name, at, started_at),
        started_at=started_at,
        finished_at=finished_at,
        target=model.Target(
            name=name, version=at, about=f"stuntllm check of {protocol}, against {compared}"
        ),
        mock=model.Mock(version=__version__),
        exit_status=int(any(result.verdict is Verdict.FAIL for result in results)),
        environment={"python": platform.python_version(), "sdk": sdk_of(protocol)},
        cases=cases,
    )


def save_samples(
    directory: Path,
    protocol: str,
    results: Sequence[Result],
    *,
    model_id: str,
    date: datetime,
    messages: bool = False,
    names: Sequence[str] = (),
) -> Path:
    """Write the answers that passed as recorded samples of `protocol`, sanitized."""
    recorded = sanitize.model_name(model_id, names)
    samples = []
    for result in results:
        answer = result.answer
        if result.verdict is not Verdict.PASS or answer is None:
            continue
        sample: dict[str, Any] = {
            "name": result.probe.name,
            "directive": dict(result.probe.directive),
            "path": result.probe.route,
            "request": {"model": recorded, **result.probe.request},
        }
        if result.probe.method == "GET":
            sample["request"] = {"method": "GET"}
        if answer.events:
            sample["stream"] = sanitize.stream(answer.events, messages=messages, names=names)
        else:
            sample["response"] = {
                "status": answer.status,
                "headers": sanitize.headers(list(answer.headers)),
                "body": sanitize.body(answer.body, messages=messages, names=names),
            }
        samples.append(sample)
    source = {
        "kind": "recording",
        "pinned": True,
        "recorded": {
            "date": date.date().isoformat(),
            "model": recorded,
            "sdk": sdk_of(protocol),
            "probe_set": PROBE_SET,
            "sanitizer": sanitize.VERSION,
        },
    }
    corpus.check_source(source)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{protocol}.json"
    document = {"protocol": protocol, "source": source, "samples": samples}
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return path
