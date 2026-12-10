"""bedrock_rerank.codec: Rerank, read and written, without a server; and through boto3."""

from __future__ import annotations

import json
from typing import Any

import botocore.exceptions
import httpx
import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_rerank.codec import BedrockRerankCodec
from stuntllm.tests.helpers import counter

CODEC = BedrockRerankCodec()
SIGNED = (
    (
        "authorization",
        "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "a1" * 32,
    ),
)
MODEL_ARN = "arn:aws:bedrock:us-east-1::foundation-model/amazon.rerank-v1:0"
TEXTS = [
    "The Eiffel Tower is in Paris.",
    "Berlin is the capital of Germany.",
    "Paris is in France.",
]


def body_of_request(texts: list[str] = TEXTS, top_n: int = 0) -> dict[str, Any]:
    configuration: dict[str, Any] = {"modelConfiguration": {"modelArn": MODEL_ARN}}
    if top_n:
        configuration["numberOfResults"] = top_n
    return {
        "queries": [{"textQuery": {"text": "What is the capital of France?"}, "type": "TEXT"}],
        "rerankingConfiguration": {
            "bedrockRerankingConfiguration": configuration,
            "type": "BEDROCK_RERANKING_MODEL",
        },
        "sources": [
            {
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {"text": text},
                },
            }
            for text in texts
        ],
    }


def plan_for(body: object, directive: dict[str, Any] | None = None) -> ResponsePlan:
    request = IncomingRequest(
        "POST", "/rerank", "rerank", {}, (), SIGNED, json.dumps(body).encode()
    )
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY)
    return build_plan(
        resolved.directive,
        CODEC.parse(request),
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def body_of(body: object, directive: dict[str, Any] | None = None) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_for(body, directive)).body)


def test_routes() -> None:
    assert CODEC.routes() == (Route("POST", "/rerank", "rerank"),)
    assert CODEC.name == "bedrock_rerank"


def test_a_request_is_read() -> None:
    request = plan_for(body_of_request(top_n=2)).request
    assert isinstance(request, RequestDescription)
    assert request.top_n == 2
    assert [source["textDocument"]["text"] for source in request.documents] == TEXTS
    assert request.body_markers[1]["textDocument"]["text"] == TEXTS[-1]


def test_the_sources_are_ranked_in_the_order_given() -> None:
    body = body_of(body_of_request(top_n=2))
    assert body == {
        "results": [
            {
                "document": {"type": "TEXT", "textDocument": {"text": TEXTS[0]}},
                "index": 0,
                "relevanceScore": 0.99,
            },
            {
                "document": {"type": "TEXT", "textDocument": {"text": TEXTS[1]}},
                "index": 1,
                "relevanceScore": 0.9801,
            },
        ]
    }
    assert len(body_of(body_of_request())["results"]) == 3
    assert body_of(body_of_request([]))["results"] == []


def test_a_json_document_is_echoed_as_it_came() -> None:
    source = {"type": "JSON", "jsonDocument": {"title": "Paris", "body": "Paris is in France."}}
    body = {
        "queries": [{"textQuery": {"text": "France?"}, "type": "TEXT"}],
        "rerankingConfiguration": {
            "bedrockRerankingConfiguration": {"modelConfiguration": {"modelArn": MODEL_ARN}},
            "type": "BEDROCK_RERANKING_MODEL",
        },
        "sources": [{"type": "INLINE", "inlineDocumentSource": source}],
    }
    assert body_of(body)["results"][0]["document"] == source


def test_the_answer_reports_no_usage_and_the_log_keeps_the_search_units() -> None:
    plan = plan_for(body_of_request(), {"search_units": 4})
    assert "usage" not in body_of(body_of_request(), {"search_units": 4})
    assert plan.usage.search_units == 4


def test_the_headers_are_the_services() -> None:
    plan = plan_for(body_of_request(), {})
    headers = dict(CODEC.encode(plan).headers)
    assert headers["x-amzn-requestid"]
    assert headers["content-type"] == "application/json"


def test_a_request_without_a_sigv4_header_is_refused_by_the_codec() -> None:
    request = IncomingRequest("POST", "/rerank", "rerank", {}, (), (), b"{}")
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(request)
    assert caught.value.kind is ErrorKind.UNAUTHORIZED


def test_there_is_no_stream() -> None:
    with pytest.raises(NotImplementedError):
        for _ in CODEC.stream(plan_for(body_of_request(), {})):
            pass


def test_errors_are_the_services() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=3)
    assert (limited.status, dict(limited.headers)["x-amzn-errortype"]) == (
        429,
        "ThrottlingException",
    )
    assert dict(limited.headers)["retry-after"] == "3"


# --- through boto3, against the in-process server ---


def rerank(bedrock_agent: Any, query: str, **options: Any) -> dict[str, Any]:
    return bedrock_agent.rerank(
        queries=[{"textQuery": {"text": query}, "type": "TEXT"}],
        rerankingConfiguration=options.pop(
            "rerankingConfiguration",
            {
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {"modelArn": MODEL_ARN},
                    "numberOfResults": 2,
                },
                "type": "BEDROCK_RERANKING_MODEL",
            },
        ),
        sources=[
            {
                "type": "INLINE",
                "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": text}},
            }
            for text in TEXTS
        ],
    )


def test_rerank_through_boto3(bedrock_agent: Any) -> None:
    response = rerank(bedrock_agent, "What is the capital of France?")
    assert [(item["index"], item["relevanceScore"]) for item in response["results"]] == [
        (0, 0.99),
        (1, 0.9801),
    ]
    assert response["results"][0]["document"]["textDocument"]["text"] == TEXTS[0]
    assert "x-amzn-requestid" in response["ResponseMetadata"]["HTTPHeaders"]


def test_the_log_keeps_what_the_answer_is_billed_in(bedrock_agent: Any, http: httpx.Client) -> None:
    rerank(
        bedrock_agent,
        'What is the capital of France? [[stuntllm:{"search_units": 3, "tag": "units"}]]',
    )
    entry = http.get("/stuntllm/requests", params={"tag": "units"}).json()["requests"][0]
    assert (entry["protocol"], entry["status"]) == ("bedrock_rerank", 200)
    assert entry["usage"]["search_units"] == 3
    assert entry["body"]["queries"][0]["textQuery"]["text"].endswith("]]")


def test_a_rate_limit_through_boto3(bedrock_agent: Any) -> None:
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        rerank(
            bedrock_agent,
            'What is the capital of France? [[stuntllm:{"fault": "429"}]]',
        )
    error = caught.value.response
    assert (error["Error"]["Code"], error["ResponseMetadata"]["HTTPStatusCode"]) == (
        "ThrottlingException",
        429,
    )


def test_a_request_without_a_sigv4_header_is_refused(http: httpx.Client) -> None:
    response = http.post("/rerank", json=body_of_request())
    assert response.status_code == 403
    assert response.headers["x-amzn-errortype"] == "AccessDeniedException"


def test_the_earlier_spelling_of_the_count_is_read_too() -> None:
    body = body_of_request(top_n=2)
    configuration = body["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    configuration.pop("numberOfResults")
    configuration["numberOfRerankedResults"] = 1
    assert len(body_of(body)["results"]) == 1
