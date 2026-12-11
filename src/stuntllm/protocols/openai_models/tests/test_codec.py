"""openai_models.codec: the Models API read, without a server."""

import json
from typing import Any

from stuntllm.core.directives import Directive
from stuntllm.core.plan import build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest
from stuntllm.protocols.openai_models.codec import MODELS, OpenAIModelsCodec, model_object
from stuntllm.tests.helpers import counter

CODEC = OpenAIModelsCodec()
NOW = 1_700_000_000


def incoming(operation: str, *, model_id: str = "") -> IncomingRequest:
    """A request to one operation, as the codec sees it once routed."""
    path = f"/v1/models/{model_id}" if operation == "retrieve" else "/v1/models"
    params = {"model_id": model_id} if model_id else {}
    return IncomingRequest("GET", path, operation, params, (), (), b"")


def answer(request: IncomingRequest) -> Response:
    """What the codec answers a request for, as the server would have it."""
    return CODEC.encode(build_plan(Directive(), CODEC.parse(request), token=counter(), now=NOW))


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def test_list_names_the_built_in_models() -> None:
    response = answer(incoming("list"))
    assert response.status == 200
    body = body_of(response)
    assert body["object"] == "list"
    assert [model["id"] for model in body["data"]] == list(MODELS)
    assert all(model == model_object(model["id"]) for model in body["data"])


def test_retrieve_returns_one_model_object() -> None:
    response = answer(incoming("retrieve", model_id=MODELS[0]))
    assert response.status == 200
    assert body_of(response) == model_object(MODELS[0])


def test_retrieve_of_an_unknown_id_is_openais_model_not_found() -> None:
    response = answer(incoming("retrieve", model_id="gpt-9"))
    assert response.status == 404
    error = body_of(response)["error"]
    assert error["code"] == "model_not_found"
    assert error["type"] == "invalid_request_error"
    assert "gpt-9" in error["message"]


def test_a_request_without_an_anthropic_header_is_claimed() -> None:
    assert CODEC.claims((("content-type", "application/json"),)) is True
    assert CODEC.claims((("anthropic-version", "2023-06-01"),)) is False


def test_the_answer_records_no_usage_and_reads_no_marker() -> None:
    parsed = CODEC.parse(incoming("list"))
    assert parsed.carries_tokens is False
    assert parsed.body_markers == ()
    assert parsed.operation == "list"


def test_the_built_in_models_are_the_ones_the_routes_answer_well() -> None:
    assert MODELS == ("gpt-4o", "gpt-4o-mini")


def test_model_object_has_openais_fields() -> None:
    model = model_object("gpt-4o")
    assert set(model) == {"id", "object", "created", "owned_by"}
    assert isinstance(model["created"], int)
