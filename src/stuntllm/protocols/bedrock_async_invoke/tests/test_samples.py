"""The documented shape of the asynchronous invocation API, checked against the mock, step by
step."""

from pathlib import Path

import httpx
import pytest

from stuntllm.conftest import SIGV4_IN_FORM
from stuntllm.tests import steps

PACKAGE = Path(__file__).parent.parent
NAMES = steps.names(PACKAGE, "invocations")


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    steps.run(http, PACKAGE, "invocations", name, headers={"Authorization": SIGV4_IN_FORM})
