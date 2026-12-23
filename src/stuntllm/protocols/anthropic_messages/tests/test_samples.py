"""The documented shape of Anthropic Messages, checked against the mock."""

from pathlib import Path

import httpx
import pytest

from stuntllm.tests import samples

PACKAGE = Path(__file__).parent.parent
DOCUMENT = "messages"
PATH = "/v1/messages"
NAMES = samples.sample_names(PACKAGE, DOCUMENT)


@pytest.mark.parametrize("name", NAMES)
def test_sample(http: httpx.Client, name: str) -> None:
    samples.run_sample(http, PACKAGE, DOCUMENT, name, path=PATH)


def test_the_samples_say_where_they_come_from() -> None:
    source = samples.load(PACKAGE, DOCUMENT)["source"]
    assert source["kind"] == "documentation"
    assert source["pinned"] is False, "a recorded sample is kept outside the repository"
    assert source["url"].startswith("https://docs.")
