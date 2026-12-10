"""The documented shape of the Videos API, checked against the mock, step by step."""

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import steps

PACKAGE = Path(__file__).parent.parent
NAMES = steps.names(PACKAGE, "videos")


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    steps.run(http, PACKAGE, "videos", name)
