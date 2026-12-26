"""The targets that are programs of their own: a client in its language, run against the mock.

A target's program is in a directory under `targets/`. It is told the mock's URL in
`STUNTLLM_URL` and writes what came of its cases to the file `STUNTLLM_CASES` names:

    {"version": "1.2.3", "cases": [{"group": "openai_chat", "name": "text",
                                    "outcome": "passed", "duration": 0.1}]}

Each case tags its requests `GROUP.NAME` in the directive, and a case passes only when the
mock's own log holds such a request: a client that answered from somewhere else did not pass.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import guard

from stuntllm import __version__
from stuntllm.coverage import save
from stuntllm.coverage.pytest_plugin import Observer, watch
from stuntllm.results import model
from stuntllm.results.pytest_plugin import MAX_DETAIL, run_id, scrub
from stuntllm.testing import running

ROOT = Path(__file__).parent.parent
TARGET_SECONDS = 600
FIVE = ("text", "stream", "tool_call", "usage", "error")


@dataclass(frozen=True)
class Program:
    """A target's program: where it is, how it starts, and the cases it has to report."""

    directory: str
    about: str
    start: tuple[str, ...]
    cases: tuple[tuple[str, str], ...]
    build: tuple[str, ...] = ()
    """What is run first, outside the guard: it compiles and runs no client."""


def cases(*groups: str, names: tuple[str, ...] = FIVE) -> tuple[tuple[str, str], ...]:
    return tuple((group, name) for group in groups for name in names)


NODE = ("node", "main.ts")
GO = ("./target.bin",)
GO_BUILD = ("go", "build", "-o", "target.bin", ".")

PROGRAMS = {
    "openai-node": Program(
        "openai-node", "OpenAI's TypeScript SDK", NODE, cases("openai_chat", "openai_responses")
    ),
    "anthropic-node": Program(
        "anthropic-node", "Anthropic's TypeScript SDK", NODE, cases("anthropic_messages")
    ),
    "ai-sdk": Program(
        "ai-sdk",
        "the Vercel AI SDK",
        NODE,
        cases("openai_chat", "openai_responses", "anthropic_messages"),
    ),
    "openai-go": Program("openai-go", "OpenAI's Go SDK", GO, cases("openai_chat"), GO_BUILD),
    "anthropic-go": Program(
        "anthropic-go", "Anthropic's Go SDK", GO, cases("anthropic_messages"), GO_BUILD
    ),
    "claude-code": Program(
        "claude-code",
        "Claude Code, headless, running a scripted session",
        NODE,
        cases("anthropic_messages", names=(*FIVE, "usage_limit", "weekly_limit")),
    ),
    "codex": Program(
        "codex",
        "Codex CLI, headless, running a scripted session",
        NODE,
        cases("openai_responses", names=(*FIVE, "usage_limit", "usage_not_included")),
    ),
}


def environment(home: Path, url: str, written: Path) -> dict[str, str]:
    """A client's whole environment: nothing of the caller's but where its tools are."""
    kept = ("PATH", "GOPATH", "GOCACHE", "GOMODCACHE", "SYSTEMROOT")
    env = {name: os.environ[name] for name in kept if name in os.environ}
    dead = "http://127.0.0.1:9"
    return {
        **env,
        "HOME": str(home),
        "TMPDIR": str(home),
        # Belt beside the guard's braces: a client that reads these goes nowhere.
        "HTTP_PROXY": dead,
        "HTTPS_PROXY": dead,
        "NO_PROXY": "127.0.0.1,localhost",
        "NODE_USE_ENV_PROXY": "1",
        "STUNTLLM_URL": url,
        "STUNTLLM_CASES": str(written),
    }


def run_program(name: str, results: Path, coverage: Path | None = None) -> bool:
    """One target's program against a fresh mock, written as a run. Says whether it passed."""
    program = PROGRAMS[name]
    directory = ROOT / "targets" / program.directory
    started = datetime.now(UTC)
    if program.build:
        subprocess.run(program.build, cwd=directory, check=True, timeout=TARGET_SECONDS)
    observer = Observer(Path(), target=name)
    with tempfile.TemporaryDirectory() as scratch, running(quiet=True) as mock:
        home = Path(scratch)
        written = home / "cases.json"
        prefix = guard.command(int(mock.url.rpartition(":")[2]))
        guard.verify(prefix)
        unwatch = watch(observer)
        try:
            ran = subprocess.run(
                [*prefix, *program.start],
                cwd=directory,
                env=environment(home, mock.url, written),
                capture_output=True,
                text=True,
                timeout=TARGET_SECONDS,
                check=False,
            )
            output, status = ran.stdout + ran.stderr, ran.returncode
        except subprocess.TimeoutExpired:
            output, status = f"no end after {TARGET_SECONDS} seconds", 1
        finally:
            unwatch()
        told = json.loads(written.read_text()) if written.exists() else {}
        # A tag counts only for a request the mock's log holds, whatever the program says.
        reached = {
            (group, case) for group, case in program.cases if mock.requests(tag=f"{group}.{case}")
        }

    version = str(told.get("version") or "unknown")
    reported = {(case["group"], case["name"]): case for case in told.get("cases", [])}
    found = []
    for group, case in program.cases:
        said = reported.get((group, case))
        if said is None:
            outcome, message = model.Outcome.NOT_RUN, "the program ended without this case"
        elif said["outcome"] != "passed":
            outcome, message = model.Outcome.FAILED, said.get("message") or "failed"
        elif (group, case) not in reached:
            outcome, message = model.Outcome.FAILED, "no request of the case reached the mock"
        else:
            outcome, message = model.Outcome.PASSED, None
        found.append(
            model.Case(
                # One id for a case across clients, so that the site lines the targets up.
                id=f"client/{group}/{case}",
                group=group,
                kind="client",
                name=case,
                outcome=outcome,
                duration=float(said.get("duration", 0)) if said else 0.0,
                message=scrub(message)[:300] if message else None,
                detail=None if outcome is model.Outcome.PASSED else scrub(output)[-MAX_DETAIL:],
            )
        )
    complete = not any(case.outcome is model.Outcome.NOT_RUN for case in found)
    passed = status == 0 and all(case.outcome is model.Outcome.PASSED for case in found)
    run = model.Run(
        id=run_id(name, version, started),
        started_at=started,
        finished_at=datetime.now(UTC),
        target=model.Target(name=name, version=version, about=program.about),
        mock=model.Mock(version=__version__, commit=os.environ.get("GITHUB_SHA")),
        complete=complete,
        exit_status=status,
        environment={"python": platform.python_version(), "system": platform.platform()},
        cases=found,
    )
    model.save(run, results / f"{run.id}.json")
    if coverage is not None:
        save(observer.observations(), coverage / f"{name}-{version}.json")
    for case_ in found:
        print(f"{case_.outcome.value:8} {case_.group}.{case_.name} {case_.message or ''}".rstrip())
    if not passed:
        print(output[-4000:])
    print(f"== {name} {version}: {'passed' if passed else 'FAILED'} ==")
    return passed
