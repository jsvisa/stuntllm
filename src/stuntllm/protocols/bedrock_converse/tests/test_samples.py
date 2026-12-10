"""The documented shape of Converse, checked against the mock."""

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import samples

PACKAGE = Path(__file__).parent.parent
DOCUMENT = "converse"
NAMES = samples.sample_names(PACKAGE, DOCUMENT)


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, signed: dict[str, str], name: str) -> None:
    samples.run_sample(
        http,
        PACKAGE,
        DOCUMENT,
        name,
        path="/model/anthropic.claude-test-v1:0/converse",
        headers=signed,
    )
