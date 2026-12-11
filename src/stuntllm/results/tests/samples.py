"""Runs for the tests of the results package: made here, with what a test needs and no more.

The mock's own tests follow the layout that the plugin's `place` reads a group and a kind from,
so the case ids here are of that form too: what a page shows of them is what it shows of a real
run.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from stuntllm.results import model

STARTED = datetime(2026, 12, 11, 6, 6, 9, tzinfo=UTC)
"""When the mock's own run of these samples started."""

NEW_AT = STARTED + timedelta(days=2, hours=6)
"""When the gateway's run started: two days after the mock's own."""

OLD_AT = STARTED - timedelta(days=3)
"""When the gateway's older, unfinished run started: three days before the mock's own."""

COMMIT = "c63f201a2809d9ae5b711143f152f8e9ea585bff"
"""A commit as git names one: 40 characters of hex."""

REPOSITORY = "https://github.com/example/stuntllm"
"""Where the mock of a sample run is published."""

GEMINI = "src/stuntllm/protocols/gemini/tests/test_conformance.py"
"""A file of the mock's own tests, as a nodeid names it."""

CORE = "src/stuntllm/core/tests/test_recorder.py"
"""Another one, of another area of the package."""

RUN_URL = f"{REPOSITORY}/actions/runs/123"
"""The page of the workflow run that made the gateway's run."""

OWN = "stuntllm-0.1.0-20261211T060609Z"
"""The id of the mock's own run."""

OLD = "litellm-1.75.5-20261208T060609Z"
"""The id of a run of the gateway at an older version: it did not finish."""

NEW = "litellm-1.77.4-20261213T120609Z"
"""The id of the gateway's run."""

INTERRUPTED = "the session was interrupted before this case ran"
"""Why a case of the old run did not run, as the plugin says it."""

PASSED = model.Outcome.PASSED
FAILED = model.Outcome.FAILED
UNSUPPORTED = model.Outcome.UNSUPPORTED
NOT_RUN = model.Outcome.NOT_RUN

GATEWAY = model.Target(name="litellm", version="1.77.4", about="the LiteLLM proxy")
"""The gateway at the version of its newer run."""

KEEPS = {"group": "core", "kind": "recorder"}
"""What puts a case in the group `core`, as the plugin's `place` would."""


def a_case(case_id: str = f"{GEMINI}::test_one", **changes: object) -> model.Case:
    """A case of the group `gemini` that passed, in 12.5 ms, unless a test says otherwise."""
    fields: dict[str, object] = {
        "id": case_id,
        "group": "gemini",
        "kind": "conformance",
        "name": case_id.rpartition("::")[2],
        "outcome": PASSED,
        "duration": 0.0125,
        "path": case_id.partition("::")[0],
        "line": 12,
    }
    return model.Case(**{**fields, **changes})


def own() -> model.Run:
    """A complete run of the mock's own suite: four cases in two groups, and all of them passed."""
    return a_run(
        OWN,
        cases=[
            a_case(f"{GEMINI}::test_one"),
            a_case(f"{GEMINI}::test_two"),
            a_case(f"{CORE}::test_keeps", **KEEPS),
            a_case(f"{CORE}::test_drops", **KEEPS),
        ],
    )


def gateway_at(started: datetime, **changes: object) -> model.Run:
    """A complete run of the gateway that started at `started`, took 7.2 s, and failed a case."""
    return a_run(
        f"litellm-1.77.4-{started.strftime('%Y%m%dT%H%M%SZ')}",
        target=GATEWAY,
        started_at=started,
        finished_at=started + timedelta(seconds=7.2),
        exit_status=1,
        cases=[
            a_case(f"{GEMINI}::test_one", duration=0.2),
            a_case(
                f"{GEMINI}::test_two",
                outcome=FAILED,
                duration=3.5,
                message="assert 200 == 400",
                detail="def test_two():\n>   assert status == 400",
            ),
            a_case(
                f"{CORE}::test_keeps",
                outcome=UNSUPPORTED,
                duration=0,
                message="the target has no request log",
                **KEEPS,
            ),
        ],
        **changes,
    )


def gateway() -> model.Run:
    """The gateway's run, made by a workflow."""
    return gateway_at(NEW_AT, run_url=RUN_URL)


def stopped() -> model.Run:
    """A run of the gateway at an older version that did not finish: it was interrupted after
    a case passed and one failed, with three left that never ran."""
    return a_run(
        OLD,
        target=model.Target(name="litellm", version="1.75.5", about="the LiteLLM proxy"),
        started_at=OLD_AT,
        finished_at=OLD_AT + timedelta(seconds=9),
        complete=False,
        exit_status=2,
        run_url=RUN_URL,
        cases=[
            a_case(f"{GEMINI}::test_one", duration=0.3),
            a_case(
                f"{GEMINI}::test_two",
                outcome=FAILED,
                duration=4.3,
                message="assert 500 == 400",
                detail={"expected": 400, "got": 500},
            ),
            a_case(f"{GEMINI}::test_three", outcome=NOT_RUN, duration=0, message=INTERRUPTED),
            a_case(f"{CORE}::test_keeps", **KEEPS),
            a_case(
                f"{CORE}::test_drops", outcome=NOT_RUN, duration=0, message=INTERRUPTED, **KEEPS
            ),
            a_case(
                f"{CORE}::test_keeps_not",
                outcome=NOT_RUN,
                duration=0,
                message=INTERRUPTED,
                **KEEPS,
            ),
        ],
    )


def cast() -> list[model.Run]:
    """Three targets as the site shows them side by side: the mock, whose cases all passed; the
    gateway at two versions, the older of which did not finish."""
    return [own(), gateway(), stopped()]


def history(count: int) -> list[model.Run]:
    """`count` runs of the gateway an hour apart, the oldest first and the newest `gateway()`'s
    time: what as many nightly builds leave in a bundle."""
    return [gateway_at(NEW_AT - timedelta(hours=back)) for back in range(count - 1, -1, -1)]


def a_run(run_id: str = OWN, **changes: object) -> model.Run:
    """A complete run of the mock's own suite, with one case that passed, unless a test says
    otherwise."""
    fields: dict[str, object] = {
        "id": run_id,
        "started_at": STARTED,
        "finished_at": STARTED + timedelta(seconds=42),
        "target": model.Target(name="stuntllm", version="0.1.0", about=model.OWN_ABOUT),
        "mock": model.Mock(version="0.1.0", commit=COMMIT, repository=REPOSITORY),
        "environment": {"python": "3.11.16", "system": "Linux"},
        "cases": [a_case()],
    }
    return model.Run(**{**fields, **changes})


def written(runs: Sequence[model.Run], folder: Path) -> Path:
    """A folder with a file per run: what the plugin leaves behind."""
    for run in runs:
        model.save(run, folder / f"{run.id}.json")
    return folder
