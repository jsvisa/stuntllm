"""What a test run saw of each operation, written when the run ends.

    uv run pytest -p stuntllm.coverage.pytest_plugin --stuntllm-coverage observed.json

It watches every request the mocks of this process answer, and keeps two facts:

- An SDK: a request of a codec's `test_conformance.py`, or of a test named there as one, that
  an official SDK sent (its own `user-agent` says so) and that was answered. The conformance
  tests parse the answer with that SDK.
- A target: a request of a target's compatibility test (`test_litellm_*.py`,
  `test_langchain.py`) that the mock answered. A target that is a program of its own is
  watched by its runner, `tools/litellm_matrix.py`.

A mock in another process is not watched.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from stuntllm import coverage
from stuntllm.server import Routed, Stuntllm

OPTION = "--stuntllm-coverage"

SDKS = {
    "openai/python": "openai",
    "asyncopenai/python": "openai",
    "anthropic/python": "anthropic",
    "asyncanthropic/python": "anthropic",
    "boto3/": "boto3",
    "google-genai-sdk/": "google-genai",
}
"""How each official SDK's `user-agent` starts or what it holds, lower-cased."""


def sdk_of(headers: tuple[tuple[str, str], ...]) -> str | None:
    """The official SDK that sent a request, as its headers say, or None."""
    told = " ".join(
        value.lower()
        for name, value in headers
        if name in ("user-agent", "x-goog-api-client", "x-fern-sdk-name")
    )
    if "cohere" in told:
        return "cohere"
    return next((sdk for mark, sdk in SDKS.items() if mark in told), None)


class Observer:
    """The requests seen so far, each kept once, under the test that is running."""

    def __init__(self, path: Path, target: str | None = None) -> None:
        self.path = path
        self.file = ""
        self.target = target
        """The target every request is of, when a runner watches a client that is not a test."""
        self.seen: set[tuple[str, str, str | None, str | None]] = set()

    def note(self, routed: Routed, incoming: Any, status: int) -> None:
        if not 200 <= status < 300:
            return
        name = PurePosixPath(self.file).name
        sdk = sdk_of(incoming.headers) if name == "test_conformance.py" else None
        target = self.target
        if name.startswith("test_litellm_"):
            target = "litellm"
        elif name == "test_langchain.py":
            target = "langchain"
        if sdk is None and target is None:
            return
        operation = routed.codec.operation_of(incoming)
        self.seen.add((routed.codec.name, operation, sdk, target))

    def observations(self) -> coverage.Observations:
        return coverage.Observations(
            observations=[
                coverage.Observation(protocol=p, operation=o, sdk=s, target=t)
                for p, o, s, t in sorted(self.seen, key=lambda one: [str(part) for part in one])
            ]
        )

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Generator[None, object, object]:
        self.file = item.nodeid.partition("::")[0]
        try:
            return (yield)
        finally:
            self.file = ""

    def pytest_sessionfinish(self) -> None:
        coverage.save(self.observations(), self.path)


def watch(observer: Observer) -> Callable[[], None]:
    """Show `observer` every request a mock of this process answers. Returns what ends it."""
    serve = Stuntllm._serve

    async def watched(self: Stuntllm, routed: Routed, incoming: Any, *rest: Any) -> Any:
        answered = await serve(self, routed, incoming, *rest)
        observer.note(routed, incoming, answered[0])
        return answered

    Stuntllm._serve = watched  # type: ignore[method-assign, assignment]
    return lambda: setattr(Stuntllm, "_serve", serve)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(OPTION, metavar="FILE", help="write what the tests saw of each operation")


def pytest_configure(config: pytest.Config) -> None:
    given = config.getoption(OPTION)
    if not given:
        return
    observer = Observer(Path(given))
    config.pluginmanager.register(observer, "stuntllm-coverage-observer")
    config.add_cleanup(watch(observer))
