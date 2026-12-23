"""anthropic_models.codec: the Models API read, without a server."""

import json
from typing import Any

from stuntllm.core.directives import Directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers
from stuntllm.protocols.anthropic_models.codec import MODELS, AnthropicModelsCodec, model_object
from stuntllm.protocols.base import IncomingRequest
from stuntllm.tests.helpers import counter

CODEC = AnthropicModelsCodec()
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
    assert [model["id"] for model in body["data"]] == list(MODELS)
    assert (body["has_more"], body["first_id"], body["last_id"]) == (False, MODELS[0], MODELS[-1])


def test_retrieve_returns_one_model_object() -> None:
    response = answer(incoming("retrieve", model_id=MODELS[0]))
    assert response.status == 200
    assert body_of(response) == model_object(MODELS[0], NOW)


def test_retrieve_of_an_unknown_id_is_404() -> None:
    response = answer(incoming("retrieve", model_id="claude-2"))
    assert response.status == 404
    assert body_of(response)["type"] == "error"


def test_a_request_with_an_anthropic_header_is_claimed() -> None:
    assert CODEC.claims((("anthropic-version", "2023-06-01"),)) is True
    assert CODEC.claims((("content-type", "application/json"),)) is False


def test_the_answer_records_no_usage_and_reads_no_marker() -> None:
    parsed = CODEC.parse(incoming("list"))
    assert parsed.carries_tokens is False
    assert parsed.body_markers == ()
    assert parsed.operation == "list"


def test_an_error_is_anthropics_body_for_the_kind() -> None:
    """The server's refusals and faults go through `error`, whose answer the Anthropic routes
    write in Anthropic's own shape, rate limit's retry-after included."""
    response = CODEC.error(ErrorKind.RATE_LIMIT)
    assert response.status == 429
    assert body_of(response)["type"] == "error"
    names = {name.lower() for name, _ in response.headers}
    assert "retry-after" in names


def test_model_object_has_anthropics_fields() -> None:
    model = model_object("claude-sonnet-4-5", NOW)
    assert set(model) == {"id", "type", "display_name", "created_at", "lifecycle"}
    assert model["type"] == "model"
    assert model["created_at"] == answers.rfc3339(NOW)
