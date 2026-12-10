"""The documented shape of the model invocation jobs API, checked against the mock, step by step."""

from pathlib import Path

import httpx
import pytest

from stuntllm.conftest import SIGV4_IN_FORM
from stuntllm.tests import steps

PACKAGE = Path(__file__).parent.parent
NAMES = steps.names(PACKAGE, "jobs")


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    steps.run(http, PACKAGE, "jobs", name, headers={"Authorization": SIGV4_IN_FORM})
