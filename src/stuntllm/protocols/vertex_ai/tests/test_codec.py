"""What is Vertex AI's own in the Gemini shape, read and written without a server: its paths,
what its answers leave out, and `predict`.

The shape itself is tested through the Gemini API's codec (`gemini/tests/test_codec.py`).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive, resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.gemini.codec import GeminiCodec
from stuntllm.protocols.gemini_compat import embeddings, http
from stuntllm.protocols.vertex_ai.codec import PUBLISHERS, VertexAICodec
from stuntllm.tests.helpers import collect, counter, parse_sse

CODEC = VertexAICodec()
MODEL = "gemini-2.5-flash"
PROJECT = "projects/stuntllm-tests/locations/us-central1/publishers/google/models"


def incoming(
    body: object,
    method: str = "generateContent",
    query: tuple[tuple[str, str], ...] = (),
    *,
    model: str = MODEL,
) -> IncomingRequest:
    return IncomingRequest(
        "POST",
        f"/v1{PUBLISHERS}",
        "vertex",
        {
            "project": "stuntllm-tests",
            "location": "us-central1",
            "publisher": "google",
            "resource": f"{model}:{method}",
        },
        query,
        (),
        json.dumps(body).encode(),
    )


def plan_for(
    body: object,
    directive: dict[str, Any] | None = None,
    *,
    method: str = "generateContent",
    query: tuple[tuple[str, str], ...] = (),
    model: str = MODEL,
) -> ResponsePlan:
    description = CODEC.parse(incoming(body, method, query, model=model))
    resolved = (
        Resolved(parse_directive(directive), Channel.BODY)
        if directive is not None
        else resolve_directive(body=description.body_markers)
    )
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def answer_of(plan: ResponsePlan) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan).body)


def test_routes() -> None:
    assert CODEC.routes() == tuple(
        Route("POST", f"/{version}{path}", "vertex")
        for version in ("v1", "v1beta1", "v1beta")
        for path in (PUBLISHERS, "/publishers/{publisher}/models/{resource}")
    )
    assert (CODEC.name, CODEC.rate_limit_headers) == ("vertex_ai", ())
    assert "predict" in CODEC.methods


def test_a_request_names_its_model_without_the_publisher() -> None:
    description = plan_for({"contents": "hi"}).request
    assert (description.protocol, description.operation, description.model) == (
        "vertex_ai",
        "generate",
        MODEL,
    )


def test_an_answer_of_vertex_ai_has_no_response_id() -> None:
    body = {"contents": "hi"}
    plan = plan_for(body)
    vertex = answer_of(plan)
    assert list(vertex) == ["candidates", "usageMetadata", "modelVersion"]
    # The same plan through the Gemini API's codec differs by that one field.
    sent = json.loads(GeminiCodec().encode(plan).body)
    assert list(sent) == ["candidates", "usageMetadata", "modelVersion", "responseId"]
    assert sent.pop("responseId") == plan.id
    assert sent == vertex


def test_a_stream_of_vertex_ai() -> None:
    plan = plan_for(
        {"contents": "hi"}, {"text": "ok"}, method="streamGenerateContent", query=(("alt", "sse"),)
    )
    chunks = [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(plan))))]
    assert [list(chunk) for chunk in chunks] == [
        ["candidates"],
        ["candidates", "usageMetadata", "modelVersion"],
    ]
    assert "responseId" not in chunks[-1]


def test_predict_reads_its_instances() -> None:
    body = {
        "instances": [
            {"content": "first"},
            {"content": "second", "task_type": "RETRIEVAL_DOCUMENT"},
        ],
        "parameters": {"outputDimensionality": 4, "autoTruncate": False},
    }
    request = plan_for(body, method="predict", model="text-embedding-005").request
    assert isinstance(request, embeddings.EmbedRequest)
    assert (request.operation, request.lengths, request.characters) == ("predict", (4, 4), 11)
    assert plan_for({"instances": []}, method="predict").request.lengths == (768,)


def test_predict_answers_a_prediction_per_instance_and_the_billable_characters() -> None:
    body = {
        "instances": [{"content": "first"}, {"content": "second"}],
        "parameters": {"outputDimensionality": 2},
    }
    assert answer_of(plan_for(body, method="predict")) == {
        "predictions": [
            {
                "embeddings": {"values": embeddings.vector(0, 2)},
                "safetyAttributes": {"blocked": False, "categories": [], "scores": []},
            },
            {
                "embeddings": {"values": embeddings.vector(1, 2)},
                "safetyAttributes": {"blocked": False, "categories": [], "scores": []},
            },
        ],
        "metadata": {"billableCharacterCount": 11},
    }


def test_the_billable_characters_are_what_the_test_set() -> None:
    body = {"instances": [{"content": "first"}]}
    plan = plan_for(body, {"characters": 99}, method="predict")
    assert answer_of(plan)["metadata"] == {"billableCharacterCount": 99}
    assert plan.usage.characters == 99


def test_predict_takes_one_length_for_all_of_its_instances() -> None:
    body = {
        "instances": [{"content": "a"}, {"content": "b"}],
        "parameters": {"outputDimensionality": 0},
    }
    assert plan_for(body, method="predict").request.lengths == (768, 768)


def test_a_marker_is_read_from_the_last_instance() -> None:
    marker = '[[stuntllm:{"tag": "last"}]]'
    body = {"instances": [{"content": marker}, {"content": "second"}]}
    assert plan_for(body, method="predict").directive.tag == ""
    body["instances"][1]["content"] = f"second {marker}"
    assert plan_for(body, method="predict").directive.tag == "last"


def test_a_batch_request_keeps_its_settings_under_embed_content_config() -> None:
    body = {
        "requests": [
            {
                "content": {"parts": [{"text": "one"}]},
                "embedContentConfig": {"outputDimensionality": 2},
            },
            {
                "content": {"parts": [{"text": "two"}]},
                "embedContentConfig": {"taskType": "RETRIEVAL_DOCUMENT"},
            },
        ]
    }
    plan = plan_for(body, method="batchEmbedContents")
    assert plan.request.lengths == (2, 3072 if "gemini-embedding" in MODEL else 768)
    assert [len(item["values"]) for item in answer_of(plan)["embeddings"]] == [2, 768]


def test_a_path_that_names_no_method_lists_predict_among_the_methods() -> None:
    odd = IncomingRequest("POST", "/v1" + PUBLISHERS, "vertex", {"resource": MODEL}, (), (), b"{}")
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(odd)
    assert caught.value.message == (
        f"{MODEL} does not name a method this mock serves: generateContent, "
        "streamGenerateContent, countTokens, embedContent, batchEmbedContents, predict, "
        "each after a model's name and a colon"
    )


def test_errors_are_in_the_shared_error_format_on_this_api_too() -> None:
    sent = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=2)
    assert isinstance(sent, Response)
    error = json.loads(sent.body)["error"]
    assert (sent.status, error["code"], error["status"]) == (429, 429, "RESOURCE_EXHAUSTED")
    assert dict(sent.headers)["retry-after"] == "2"
    assert error["details"][-1]["retryDelay"] == "2s"
    assert dict(CODEC.error(ErrorKind.SERVER_ERROR).headers) == {"content-type": http.JSON_TYPE}
