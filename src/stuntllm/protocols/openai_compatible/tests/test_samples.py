"""The documented shape of an OpenAI-compatible provider, checked against the mock."""

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import samples

PACKAGE = Path(__file__).parent.parent
DOCUMENT = "deepseek"
NAMES = samples.sample_names(PACKAGE, DOCUMENT)


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    samples.run_sample(http, PACKAGE, DOCUMENT, name, path="/deepseek/chat/completions")
