"""The target runner's own judgment, and its guard: with stand-ins, no client is run."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from stuntllm.results import model

sys.path.insert(0, str(Path(__file__).parents[3] / "tools"))

import guard
import targets

FAKE = """
import json, os, urllib.request
directive = json.dumps({"text": "hi", "tag": "openai_chat.text"})
body = {"model": "m", "messages": [{"role": "user", "content": f"[[stuntllm:{directive}]]"}]}
request = urllib.request.Request(
    os.environ["STUNTLLM_URL"] + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"content-type": "application/json"},
)
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request).read()
said = [
    {"group": "openai_chat", "name": "text", "outcome": "passed"},
    # Claimed, and no request of it was sent.
    {"group": "openai_chat", "name": "stream", "outcome": "passed"},
]
with open(os.environ["STUNTLLM_CASES"], "w") as out:
    json.dump({"version": "1.2.3", "cases": said}, out)
"""


def test_a_case_passes_only_when_its_request_reached_the_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "main.py").write_text(FAKE)
    program = targets.Program(
        str(tmp_path),
        "a stand-in",
        (sys.executable, "main.py"),
        targets.cases("openai_chat", names=("text", "stream", "tool_call")),
    )
    monkeypatch.setitem(targets.PROGRAMS, "fake", program)
    # The stand-in is this repository's own code: what is under test is the judgment.
    monkeypatch.setattr(guard, "command", lambda port: [])
    monkeypatch.setattr(guard, "verify", lambda prefix: None)

    assert not targets.run_program("fake", tmp_path / "runs", tmp_path / "observed")

    (written,) = (tmp_path / "runs").iterdir()
    run = model.Run.model_validate_json(written.read_text())
    assert (run.target.name, run.target.version, run.complete) == ("fake", "1.2.3", False)
    assert {case.id: case.outcome for case in run.cases} == {
        "client/openai_chat/text": model.Outcome.PASSED,
        "client/openai_chat/stream": model.Outcome.FAILED,
        "client/openai_chat/tool_call": model.Outcome.NOT_RUN,
    }
    assert (tmp_path / "observed" / "fake-1.2.3.json").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in prefixes are POSIX commands")
def test_a_client_that_could_get_out_is_not_started() -> None:
    with pytest.raises(guard.UnconfinedError):
        guard.verify(["false"])
    guard.verify(["true"])


STAND_INS = {
    # sudo-rs: it ignores -E and hands over an environment of its own.
    "sudo": 'exec /usr/bin/env -i PATH="$STAND_INS:/usr/bin:/bin" HOME=/root '
    'SUDO_UID=1000 SUDO_GID=1000 "$@"',
    "unshare": 'while [ "$1" != -- ]; do shift; done\nshift\nexec "$@"',
    "ip": "exit 0",
    "getent": 'echo "someone:x:1000:1000::/nonexistent:/bin/sh"',
    "mount": 'echo "$@" >> "$STAND_INS/mounted"',
    "setpriv": 'while [ "$1" != -- ]; do shift; done\nshift\nexec "$@"',
}


@pytest.mark.skipif(sys.platform == "win32", reason="confine.sh is a POSIX shell script")
def test_confine_hands_over_what_sudo_drops(tmp_path: Path) -> None:
    """Go's build finds its caches under HOME, and a run records its commit from GITHUB_SHA."""
    for name, script in STAND_INS.items():
        stand_in = tmp_path / name
        # sudo's own stand-in is told where the others are, since it forgets PATH.
        stand_in.write_text(f"#!/bin/sh\nSTAND_INS='{tmp_path}'\nexport STAND_INS\n{script}\n")
        stand_in.chmod(0o755)
    given = {
        "HOME": "/home/a runner",
        "GOCACHE": "/caches/go build",
        "GOMODCACHE": "/caches/mod",
        "GITHUB_SHA": "0123abc",
    }
    confine = Path(__file__).parents[3] / "tools" / "confine.sh"
    told = subprocess.run(
        [str(confine), "env"],
        env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", **given},
        capture_output=True,
        text=True,
        check=True,
    )
    inside = dict(line.split("=", 1) for line in told.stdout.splitlines() if "=" in line)
    assert {name: inside.get(name) for name in given} == given
    assert "GOPATH" not in inside


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS's")
def test_the_sandbox_refuses_the_way_out() -> None:
    guard.verify(guard.command(9))


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS's")
@pytest.mark.parametrize("name", [".claude/settings.json", ".codex/made", ".claude.json"])
def test_the_sandbox_keeps_a_config_home_from_being_written(name: str, tmp_path: Path) -> None:
    home = tmp_path.resolve() / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".codex").mkdir()
    written = home / name
    wrote = subprocess.run(
        [*guard.command(9, home), "/usr/bin/touch", str(written)], capture_output=True, check=False
    )
    assert wrote.returncode != 0
    assert not written.exists()


def confined(tmp_path: Path, account: Path | None, env: dict[str, str]) -> tuple[int, list[str]]:
    """`confine.sh true` with stand-ins, for an account whose home is `account`: its exit
    status, and what it mounted over."""
    entry = f'echo "someone:x:1000:1000::{account}:/bin/sh"' if account else "exit 2"
    for name, script in {**STAND_INS, "getent": entry}.items():
        stand_in = tmp_path / name
        stand_in.write_text(f"#!/bin/sh\nSTAND_INS='{tmp_path}'\nexport STAND_INS\n{script}\n")
        stand_in.chmod(0o755)
    confine = Path(__file__).parents[3] / "tools" / "confine.sh"
    ran = subprocess.run(
        [str(confine), "true"],
        env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", **env},
        capture_output=True,
        check=False,
    )
    mounted = tmp_path / "mounted"
    lines = mounted.read_text().splitlines() if mounted.exists() else []
    return ran.returncode, [line.split()[-1] for line in lines]


def configured(home: Path) -> list[str]:
    """A home with every directory `confine.sh` covers, and their paths."""
    paths = [home / name for name in guard.HIDDEN if not name.startswith("Library/")]
    for path in paths:
        path.mkdir(parents=True)
    return [str(path) for path in paths]


@pytest.mark.skipif(sys.platform == "win32", reason="confine.sh is a POSIX shell script")
@pytest.mark.parametrize("home", ["account", "elsewhere", "unset"])
def test_confine_covers_the_accounts_home_and_homes_own(home: str, tmp_path: Path) -> None:
    wanted = configured(tmp_path / "account")
    env = {}
    if home != "unset":
        env["HOME"] = str(tmp_path / home)
    if home == "elsewhere":
        wanted += configured(tmp_path / home)
    assert confined(tmp_path, tmp_path / "account", env) == (0, wanted)


@pytest.mark.skipif(sys.platform == "win32", reason="confine.sh is a POSIX shell script")
def test_confine_runs_nothing_for_a_user_with_no_home(tmp_path: Path) -> None:
    status, mounted = confined(tmp_path, None, {"HOME": str(tmp_path)})
    assert status != 0
    assert mounted == []


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "getuid") and os.getuid() == 0),
    reason="permission bits do not hold root back",
)
@pytest.mark.parametrize("left", ["readable", "writable", "covered"])
def test_verify_fails_where_a_config_home_is_within_reach(
    left: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, file = tmp_path / ".claude", tmp_path / ".netrc"
    directory.mkdir()
    (directory / "settings.json").write_text("real")
    file.write_text("real")
    modes = {"readable": (0o500, 0o400), "writable": (0o200, 0o200), "covered": (0, 0)}[left]
    monkeypatch.setattr(guard, "homes", lambda: [tmp_path])
    # What is tried here is the second half: the way out is taken as refused.
    monkeypatch.setattr(guard, "ESCAPE", "")
    directory.chmod(modes[0])
    file.chmod(modes[1])
    try:
        if left == "covered":
            guard.verify([])
        else:
            with pytest.raises(guard.UnconfinedError, match=r"tools/confine\.sh"):
                guard.verify([])
    finally:
        directory.chmod(0o700)
        file.chmod(0o600)


def test_the_agent_targets_ask_for_the_subscription_cases() -> None:
    for name, *new in (
        ("claude-code", "usage_limit", "weekly_limit"),
        ("codex", "usage_limit", "usage_not_included"),
    ):
        program = targets.PROGRAMS[name]
        names = [case_name for _, case_name in program.cases]
        assert [case for case in new if case in names] == list(new)
