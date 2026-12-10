"""The documented shape of the Gemini API's answers, checked against the mock."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import samples

PACKAGE = Path(__file__).parent.parent
DOCUMENT = "gemini"
NAMES = samples.sample_names(PACKAGE, DOCUMENT)


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    samples.run_sample(http, PACKAGE, DOCUMENT, name, path="/v1beta/models/x:generateContent")
