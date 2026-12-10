"""The documented shape of the Responses API, checked against the mock."""

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import samples

PACKAGE = Path(__file__).parent.parent
DOCUMENT = "responses"
NAMES = samples.sample_names(PACKAGE, DOCUMENT)


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    samples.run_sample(http, PACKAGE, DOCUMENT, name, path="/v1/responses")
