"""The documented shape of Vertex AI's answers, checked against the mock."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import samples

PACKAGE = Path(__file__).parent.parent
DOCUMENT = "vertex_ai"
NAMES = samples.sample_names(PACKAGE, DOCUMENT)


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    path = "/v1/projects/x/locations/us-central1/publishers/google/models/x:generateContent"
    samples.run_sample(http, PACKAGE, DOCUMENT, name, path=path)
