"""Titan Image Generator and Nova Canvas through InvokeModel, without a server; and via boto3."""

from __future__ import annotations

import base64
import json
from typing import Any

import botocore.exceptions
import httpx
import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive, resolve_directive
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest
from stuntllm.protocols.bedrock_invoke.codec import BedrockInvokeCodec
from stuntllm.tests.helpers import counter
from stuntllm.transports import samples

CODEC = BedrockInvokeCodec()
SIGNED = (
    (
        "authorization",
        "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "a1" * 32,
    ),
)
TITAN = "amazon.titan-image-generator-v1"
TITAN_V2 = "amazon.titan-image-generator-v2:0"
NOVA = "amazon.nova-canvas-v1:0"
PNG = samples.image()


def titan_body(number: int | None = None) -> dict[str, Any]:
    config: dict[str, Any] = {"quality": "standard", "height": 1024, "width": 1024, "cfgScale": 8.0}
    if number is not None:
        config["numberOfImages"] = number
    return {
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {"text": "A vintage-style poster of a shy robot"},
        "imageGenerationConfig": config,
    }


def nova_body(number: int | None = None) -> dict[str, Any]:
    body = titan_body(number)
    body["imageGenerationConfig"] = {"numberOfImages": number or 1, "aspectRatio": "16:9"}
    body["textToImageParams"] = {
        **body["textToImageParams"],
        "quality": "standard",
        "cfgScale": 6.5,
    }
    return body


def plan_for(model: str, body: object, directive: dict[str, Any] | None = None) -> ResponsePlan:
    """Parse an InvokeModel body for `model` and build the plan, as the server would."""
    request = IncomingRequest(
        "POST",
        "/model/{modelId}/invoke",
        "invoke",
        {"modelId": model},
        (),
        SIGNED,
        json.dumps(body).encode(),
    )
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


def test_titan_image_generator_answers_base64_strings() -> None:
    body = body_of(TITAN, titan_body(2))
    assert list(body) == ["images"]
    assert len(body["images"]) == 2
    assert base64.b64decode(body["images"][0]).startswith(b"\x89PNG")


def test_nova_canvas_answers_objects_beside_a_null_error() -> None:
    body = body_of(NOVA, nova_body(2))
    assert body["error"] is None
    (image,) = body["images"][:1]
    assert list(image) == ["bytesBase64Encoded"]
    assert base64.b64decode(image["bytesBase64Encoded"]) == PNG.data


def test_how_many_images_an_answer_carries() -> None:
    assert len(body_of(TITAN, titan_body())["images"]) == 1
    assert len(body_of(TITAN, titan_body(), {"images": 3})["images"]) == 3
    assert len(body_of(NOVA, nova_body(2), {"images": 3})["images"]) == 2, (
        "the request's count wins"
    )
    plan = plan_for(TITAN, titan_body(), {"images": 2})
    assert plan.usage.images == 2


@pytest.mark.parametrize("model", [TITAN, TITAN_V2, NOVA])
def test_every_task_of_the_family_is_answered_with_the_picture(model: str) -> None:
    """A task that edits a picture takes one as input; the mock answers with its own regardless."""
    body = {
        "taskType": "BACKGROUND_REMOVAL",
        "backgroundRemovalParams": {"image": base64.b64encode(PNG.data).decode()},
    }
    answer = body_of(model, body)
    assert len(answer["images"]) == 1


def test_a_marker_is_read_from_the_prompt() -> None:
    body = titan_body()
    body["textToImageParams"]["text"] = 'a shy robot [[stuntllm:{"images": 4, "tag": "img"}]]'
    plan = plan_for(TITAN, body)
    assert (plan.directive.images, plan.directive.tag) == (4, "img")


def test_the_headers_are_the_services() -> None:
    plan = plan_for(TITAN, titan_body(), {})
    headers = dict(CODEC.encode(plan).headers)
    assert headers["content-type"] == "application/json"
    assert headers["x-amzn-requestid"]


def test_a_content_filter_is_a_validation_error_because_an_image_has_no_stop_reason() -> None:
    response = CODEC.encode(plan_for(NOVA, nova_body(), {"fault": "content_filter"}))
    assert response.status == 400
    assert json.loads(response.body)["message"].startswith("The model generated content")


# --- through boto3, against the in-process server ---


def invoked(bedrock: Any, model: str, body: dict[str, Any]) -> dict[str, Any]:
    response = bedrock.invoke_model(modelId=model, body=json.dumps(body).encode())
    assert response["contentType"] == "application/json"
    return json.loads(response["body"].read())


def test_titan_through_boto3(bedrock: Any) -> None:
    body = invoked(bedrock, TITAN_V2, titan_body(2))
    assert [len(base64.b64decode(carried)) for carried in body["images"]] == [PNG.size, PNG.size]


def test_nova_canvas_through_boto3(bedrock: Any) -> None:
    body = invoked(bedrock, NOVA, nova_body())
    assert body["error"] is None
    assert base64.b64decode(body["images"][0]["bytesBase64Encoded"]).startswith(b"\x89PNG")


def test_the_log_keeps_the_images_and_no_byte_of_the_input(
    bedrock: Any, http: httpx.Client
) -> None:
    body = {
        "taskType": "INPAINTING",
        "inPaintingParams": {
            "image": base64.b64encode(PNG.data).decode(),
            "text": 'add a lighthouse [[stuntllm:{"images": 2, "tag": "edit"}]]',
        },
    }
    invoked(bedrock, TITAN, body)
    entry = http.get("/stuntllm/requests", params={"tag": "edit"}).json()["requests"][0]
    assert entry["usage"]["images"] == 2
    described = entry["body"]["inPaintingParams"]["image"]
    assert described == {"content_type": "image/png", "size": PNG.size}
    assert base64.b64encode(PNG.data).decode() not in http.get("/stuntllm/requests").text


def test_a_content_filter_through_boto3(bedrock: Any) -> None:
    body = nova_body()
    body["textToImageParams"]["text"] = 'a robot [[stuntllm:{"fault": "content_filter"}]]'
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.invoke_model(modelId=NOVA, body=json.dumps(body).encode())
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ValidationException",
        400,
    )


def test_a_rate_limit_through_boto3(bedrock: Any) -> None:
    body = titan_body()
    body["textToImageParams"]["text"] = 'a robot [[stuntllm:{"fault": "429"}]]'
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock.invoke_model(modelId=TITAN, body=json.dumps(body).encode())
    assert caught.value.response["Error"]["Code"] == "ThrottlingException"
