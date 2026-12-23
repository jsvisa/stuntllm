"""The target runner's own judgment, and its guard: with stand-ins, no client is run."""

from __future__ import annotations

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


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS's")
def test_the_sandbox_refuses_the_way_out() -> None:
    guard.verify(guard.command(9))
