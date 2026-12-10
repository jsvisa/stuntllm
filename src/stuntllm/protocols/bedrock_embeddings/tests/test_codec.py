"""Titan and Cohere embeddings through Bedrock's InvokeModel, without a server; and via boto3."""

from __future__ import annotations

import base64
import json
import uuid
from typing import Any

import botocore.exceptions
import httpx
import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive, resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError
from stuntllm.protocols.bedrock_embeddings import cohere, titan
from stuntllm.protocols.bedrock_embeddings.titan import V2 as TITAN_V2
from stuntllm.protocols.bedrock_invoke.codec import BedrockInvokeCodec
from stuntllm.tests.helpers import counter

CODEC = BedrockInvokeCodec()
SIGNED = (
    (
        "authorization",
        "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "a1" * 32,
    ),
)
TITAN_V1 = "amazon.titan-embed-text-v1"
TITAN_G1 = "amazon.titan-embed-g1-text-v1"
COHERE_V3 = "cohere.embed-english-v3"
COHERE_V4 = "cohere.embed-v4:0"


def plan_for(model: str, body: object, directive: dict[str, Any] | None = None) -> ResponsePlan:
    """Parse an InvokeModel body for `model` and build the plan for `directive`."""
    route = "/model/{modelId}/invoke"
    signed = json.dumps(body).encode()
    request = IncomingRequest("POST", route, "invoke", {"modelId": model}, (), SIGNED, signed)
    description = CODEC.parse(request)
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


def body_of(model: str, body: object, directive: dict[str, Any] | None = None) -> dict[str, Any]:
    response: Response = CODEC.encode(plan_for(model, body, directive))
    assert response.status == 200
    return json.loads(response.body)


# --- Titan ---


@pytest.mark.parametrize("model", [TITAN_V1, TITAN_G1])
def test_the_first_two_titan_models_answer_1536_floats_and_their_token_count(model: str) -> None:
    body = body_of(model, {"inputText": "A photo of a shy robot"}, {"input": 8})
    assert list(body) == ["embedding", "inputTextTokenCount"]
    assert len(body["embedding"]) == 1536
    assert body["inputTextTokenCount"] == 8
    assert all(-0.5 <= value < 0.5 for value in body["embedding"])


def test_titan_v2_answers_the_length_asked_for_or_1024() -> None:
    assert len(body_of(f"{TITAN_V2}:0", {"inputText": "a"})["embedding"]) == 1024
    assert len(body_of(f"{TITAN_V2}:0", {"inputText": "a", "dimensions": 256})["embedding"]) == 256
    assert len(body_of(f"{TITAN_V2}:0", {"inputText": "a", "dimensions": 7})["embedding"]) == 1024


def test_titan_v2_answers_its_vectors_by_type_when_asked() -> None:
    config = {"outputEmbeddingLength": 512, "embeddingTypes": ["float", "binary"]}
    body = body_of(f"{TITAN_V2}:0", {"inputText": "a", "embeddingConfig": config})
    assert list(body) == ["embedding", "inputTextTokenCount", "embeddingByType"]
    assert len(body["embedding"]) == 512
    assert len(body["embeddingByType"]["float"]) == 512
    packed = base64.b64decode(body["embeddingByType"]["binary"])
    assert len(packed) == 64, "one bit per value, packed into bytes"


def test_titan_reads_a_marker_in_its_text() -> None:
    plan = plan_for(TITAN_V1, {"inputText": 'a text [[stuntllm:{"input": 3}]]'})
    assert plan.directive.input == 3


def test_a_vector_is_reproducible() -> None:
    first = body_of(TITAN_V1, {"inputText": "a"})["embedding"]
    assert body_of(TITAN_V1, {"inputText": "another"})["embedding"] == first


# --- Cohere ---


def test_cohere_v3_answers_a_vector_per_text_and_no_token_count() -> None:
    body = body_of(COHERE_V3, {"texts": ["first", "second"], "input_type": "search_query"})
    assert list(body) == ["embeddings", "id"]
    assert len(body["embeddings"]) == 2
    assert all(len(values) == 1024 for values in body["embeddings"])
    assert body["embeddings"][0] != body["embeddings"][1]
    assert uuid.UUID(body["id"])


def test_cohere_v4_answers_under_a_key_per_form() -> None:
    asked = {"texts": ["a"], "input_type": "search_document", "embedding_types": ["float", "int8"]}
    body = body_of(COHERE_V4, asked)
    assert list(body["embeddings"]) == ["float", "int8"]
    assert len(body["embeddings"]["float"][0]) == 1536
    assert all(-128 <= value <= 127 for value in body["embeddings"]["int8"][0])
    assert body["response_type"] == "embeddings_by_type"
    plain = body_of(COHERE_V4, {"texts": ["a"], "input_type": "search_document"})
    assert (list(plain["embeddings"]), plain["response_type"]) == (["float"], "embeddings_float")


def test_cohere_forms() -> None:
    values = [0.25, -0.25, 0.5, -0.5]
    assert cohere.in_form(values, "float") == values
    assert cohere.in_form(values, "int8") == [round(value * 127) for value in values]
    assert cohere.in_form(values, "uint8") == [round(value * 127) + 128 for value in values]
    assert len(base64.b64decode(cohere.in_form(values, "bit"))) == 1


def test_cohere_reads_a_marker_in_the_last_text() -> None:
    plan = plan_for(COHERE_V3, {"texts": ["one", 'two [[stuntllm:{"tag": "cohere"}]]']})
    assert plan.directive.tag == "cohere"


def test_every_model_keeps_the_invoke_route_and_its_protocol() -> None:
    for model in (TITAN_V1, f"{TITAN_V2}:0", COHERE_V3, COHERE_V4):
        request = plan_for(model, {"inputText": "a", "texts": ["a"]}).request
        assert (request.protocol, request.operation, request.model) == (
            "bedrock_invoke",
            "invoke",
            model,
        )


def test_a_family_is_not_invoked_with_a_stream() -> None:
    route = "/model/{modelId}/invoke-with-response-stream"
    request = IncomingRequest(
        "POST", route, "invoke_stream", {"modelId": TITAN_V1}, (), SIGNED, b'{"inputText": "a"}'
    )
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(request)
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    assert TITAN_V1 in caught.value.message


def test_the_titan_family_spelling() -> None:
    assert (
        titan.describe("bedrock_invoke", "invoke", TITAN_G1, {"inputText": "a"}).dimensions == 1536
    )


# --- through boto3, against the in-process server ---


def invoked(bedrock: Any, model: str, body: dict[str, Any]) -> dict[str, Any]:
    response = bedrock.invoke_model(modelId=model, body=json.dumps(body).encode())
    assert response["contentType"] == "application/json"
    return json.loads(response["body"].read())


def test_titan_v2_through_boto3(bedrock: Any) -> None:
    body = invoked(
        bedrock,
        f"{TITAN_V2}:0",
        {"inputText": 'a text [[stuntllm:{"input": 21, "tag": "titan"}]]', "dimensions": 256},
    )
    assert len(body["embedding"]) == 256
    assert body["inputTextTokenCount"] == 21


def test_cohere_v3_through_boto3(bedrock: Any) -> None:
    body = invoked(bedrock, COHERE_V3, {"texts": ["a", "b"], "input_type": "search_document"})
    assert [len(values) for values in body["embeddings"]] == [1024, 1024]


def test_the_log_keeps_the_token_count_titan_reports(bedrock: Any, http: httpx.Client) -> None:
    invoked(bedrock, TITAN_V1, {"inputText": 'a text [[stuntllm:{"input": 21, "tag": "titan"}]]'})
    entry = http.get("/stuntllm/requests", params={"tag": "titan"}).json()["requests"][0]
    assert (entry["protocol"], entry["model"], entry["usage"]["input_tokens"]) == (
        "bedrock_invoke",
        TITAN_V1,
        21,
    )


def test_a_stream_of_an_embeddings_model_is_a_validation_error(bedrock: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.invoke_model_with_response_stream(
            modelId=f"{TITAN_V2}:0", body=b'{"inputText": "a"}'
        )
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ValidationException",
        400,
    )


def test_a_content_filter_leaves_the_vectors_as_they_are() -> None:
    """An embeddings answer has no stop reason and no error to say it was filtered with."""
    for model in (TITAN_V1, COHERE_V3):
        body = body_of(model, {"inputText": "a", "texts": ["a"]}, {"fault": "content_filter"})
        assert "embedding" in body or "embeddings" in body
