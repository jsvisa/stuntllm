"""The Models API through the providers' SDKs: an answer is right only if it parses."""

from typing import Any

import httpx
import pytest
from anthropic import Anthropic
from openai import NotFoundError, OpenAI

from stuntllm.protocols.anthropic_models.codec import MODELS as ANTHROPIC_MODELS
from stuntllm.protocols.openai_models.codec import MODELS as OPENAI_MODELS


def test_the_openai_sdk_reads_the_list_and_one_model(openai_client: OpenAI) -> None:
    listed = list(openai_client.models.list())
    assert [model.id for model in listed] == list(OPENAI_MODELS)
    assert all(model.owned_by == "stuntllm" for model in listed)
    model = openai_client.models.retrieve(OPENAI_MODELS[0])
    assert (model.id, model.object) == (OPENAI_MODELS[0], "model")


def test_the_openai_sdk_reports_an_unknown_model_as_not_found(openai_client: OpenAI) -> None:
    with pytest.raises(NotFoundError) as raised:
        openai_client.models.retrieve("gpt-9")
    assert raised.value.status_code == 404


def test_the_anthropic_sdk_reads_the_list_and_one_model(anthropic_client: Anthropic) -> None:
    listed = list(anthropic_client.models.list())
    assert [model.id for model in listed] == list(ANTHROPIC_MODELS)
    assert all(model.type == "model" for model in listed)
    model = anthropic_client.models.retrieve(ANTHROPIC_MODELS[0])
    assert (model.id, model.type) == (ANTHROPIC_MODELS[0], "model")


def test_one_path_two_shapes_the_headers_say_which(http: httpx.Client) -> None:
    openai_answer: dict[str, Any] = http.get("/v1/models").json()
    assert openai_answer["object"] == "list"
    anthropic_answer: dict[str, Any] = http.get(
        "/v1/models", headers={"anthropic-version": "2023-06-01"}
    ).json()
    assert anthropic_answer["has_more"] is False
    assert anthropic_answer["data"][0]["type"] == "model"
