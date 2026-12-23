"""The Embeddings request spec: what it refuses in the API's words, and what it takes."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.openai_embeddings import validate, validate_azure


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"input": "a", "temperature": 1}, "Unrecognized request argument supplied: temperature"),
        ({"input": "a", "metadata": {}}, "Unrecognized request argument supplied: metadata"),
        ({}, "Missing required parameter: 'input'."),
        ({"input": "a", "encoding_format": "hex"}, "'hex' is not one of"),
        ({"input": "a", "dimensions": 0}, "0 is below the minimum of 1"),
    ],
)
def test_what_is_refused(body: dict[str, Any], said: str) -> None:
    assert said in validate({"model": "m", **body})[0]


@pytest.mark.parametrize("given", ["a", ["a", "b"], [1, 2], [[1], [2, 3]]])
def test_every_form_of_input_is_taken(given: object) -> None:
    assert validate({"model": "m", "input": given, "encoding_format": "base64"}) == []


def test_only_a_deployment_may_leave_the_model_out() -> None:
    assert validate({"input": "a"})
    assert validate_azure({"input": "a"}) == []
