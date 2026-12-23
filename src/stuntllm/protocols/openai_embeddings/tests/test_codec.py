"""openai_embeddings.codec: Embeddings, read and written, without a server; and over the SDK."""

from __future__ import annotations

import base64
import json
import struct
from typing import Any

import openai
import pytest
from openai import OpenAI

from stuntllm.core.faults import ErrorKind
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_compat import embeddings
from stuntllm.protocols.openai_embeddings.codec import OpenAIEmbeddingsCodec
from stuntllm.tests.helpers import plan_from

CODEC = OpenAIEmbeddingsCodec()
PATH = "/v1/embeddings"
REQUEST = {"model": "text-embedding-test", "input": ["The food was delicious and the waiter..."]}
MODEL = "text-embedding-test"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def incoming(body: object) -> IncomingRequest:
    return IncomingRequest("POST", PATH, "embeddings", {}, (), (), json.dumps(body).encode())


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    plan = plan_from(CODEC, {**REQUEST, **request}, directive)
    return json.loads(CODEC.encode(plan).body)


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/v1/embeddings", "embeddings"),
        Route("POST", "/embeddings", "embeddings"),
    )


def test_parse_counts_the_inputs_and_reads_the_vector_asked_for() -> None:
    description = CODEC.parse(
        incoming(
            {**REQUEST, "dimensions": 256, "encoding_format": "base64", "metadata": {"case": "x"}}
        )
    )
    assert (description.protocol, description.operation, description.model) == (
        "openai_embeddings",
        "embeddings",
        MODEL,
    )
    assert (description.inputs, description.dimensions, description.encoding_format) == (
        1,
        256,
        "base64",
    )
    assert description.body_markers == (REQUEST["input"][-1], {"case": "x"})
    assert description.stream is False
    one = CODEC.parse(incoming({"model": MODEL, "input": "a string"}))
    assert one.inputs == 1
    three = CODEC.parse(incoming({"model": MODEL, "input": ["a", "b", "c"]}))
    assert three.inputs == 3


def test_a_badly_shaped_vector_request_falls_back_to_the_default() -> None:
    description = CODEC.parse(
        incoming({"model": MODEL, "input": ["a"], "dimensions": 0, "encoding_format": "odd"})
    )
    assert (description.dimensions, description.encoding_format) == (1536, "float")


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming("text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the answer ---


def test_the_embedding_list() -> None:
    plan = plan_from(CODEC, {**REQUEST, "dimensions": 3}, {"input": 8})
    body = json.loads(CODEC.encode(plan).body)
    assert body["object"] == "list"
    assert body["model"] == MODEL
    assert body["usage"] == {"prompt_tokens": 8, "total_tokens": 8}
    assert len(body["data"]) == 1
    assert body["data"][0]["object"] == "embedding"
    assert body["data"][0]["index"] == 0
    assert len(body["data"][0]["embedding"]) == 3
    assert all(isinstance(value, float) for value in body["data"][0]["embedding"])
    assert dict(CODEC.encode(plan).headers)["x-request-id"] == plan.id


def test_one_embedding_per_input_with_its_own_index() -> None:
    data = body_of({}, dimensions=4, input=["a", "b", "c"])["data"]
    assert [item["index"] for item in data] == [0, 1, 2]
    assert data[0]["embedding"] != data[1]["embedding"] != data[2]["embedding"]


def test_the_default_vector_has_1536_dimensions() -> None:
    assert len(body_of({})["data"][0]["embedding"]) == 1536


def test_dimensions_written_as_a_whole_float_are_the_dimensions() -> None:
    assert len(body_of({}, dimensions=4.0)["data"][0]["embedding"]) == 4


def test_base64_encoding_is_float32_little_endian() -> None:
    data = body_of({}, dimensions=3, encoding_format="base64")["data"][0]["embedding"]
    floats = embeddings.vector(0, 3)
    assert data == base64.b64encode(struct.pack("<3f", *floats)).decode()


def test_vectors_are_reproducible() -> None:
    assert embeddings.vector(2, 5) == embeddings.vector(2, 5)
    assert embeddings.vector(2, 5) != embeddings.vector(3, 5)


def test_errors_use_openais_format() -> None:
    response = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=9)
    assert response.status == 429
    assert dict(response.headers)["retry-after"] == "9"
    assert json.loads(response.body)["error"]["code"] == "rate_limit_exceeded"


# --- through the official SDK ---


def test_embeddings_through_the_sdk(openai_client: OpenAI) -> None:
    created = openai_client.embeddings.create(model=MODEL, input=["first", "second"])
    assert created.object == "list"
    assert created.model == MODEL
    assert [item.index for item in created.data] == [0, 1]
    assert len(created.data[0].embedding) == 1536
    assert all(isinstance(value, float) for value in created.data[0].embedding)
    assert (created.usage.prompt_tokens, created.usage.total_tokens) == (10, 10)


def test_usage_through_the_sdk(openai_client: OpenAI) -> None:
    created = openai_client.embeddings.create(model=MODEL, input=[f"a string {marker(input=21)}"])
    assert (created.usage.prompt_tokens, created.usage.total_tokens) == (21, 21)


def test_dimensions_and_base64_through_the_sdk(openai_client: OpenAI) -> None:
    created = openai_client.embeddings.create(
        model=MODEL, input=["hello"], dimensions=8, encoding_format="base64"
    )
    assert isinstance(created.data[0].embedding, str)
    assert len(struct.unpack("<8f", base64.b64decode(created.data[0].embedding))) == 8


def test_a_rate_limit_through_the_sdk(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.embeddings.create(
            model=MODEL, input=[f"hello {marker(fault='429', retry_after=0)}"]
        )
    assert caught.value.status_code == 429
