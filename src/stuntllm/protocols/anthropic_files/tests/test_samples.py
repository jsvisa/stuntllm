"""The documented shape of the Files API, checked against the mock, step by step."""

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import steps

PACKAGE = Path(__file__).parent.parent
NAMES = steps.names(PACKAGE, "files")
SIGNED = {"anthropic-version": "2023-06-01"}
"""`/v1/files` is OpenAI's too: a request with an `anthropic-*` header is Anthropic's."""


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    steps.run(http, PACKAGE, "files", name, headers=SIGNED)
