"""boto3 as the client of the asynchronous invocation API: an answer is right only if the AWS SDK
parses it."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import botocore.exceptions
import httpx
import pytest

from stuntllm.conftest import boto
from stuntllm.core.recorder import REDACTED

MODEL = "example.video-test-v1:0"
MODEL_ARN = re.compile(r"arn:aws:bedrock:us-east-1:[0-9]{12}:foundation-model/.+")
ARN = re.compile(r"arn:aws:bedrock:us-east-1:[0-9]{12}:async-invoke/[a-z0-9]{12}")
OUTPUT = {"s3OutputDataConfig": {"s3Uri": "s3://example-bucket/output/"}}
OPERATIONS = ("StartAsyncInvoke", "GetAsyncInvoke", "ListAsyncInvokes")
RUNNING = ("InProgress",)


def start(client: Any, text: str = "A cat walking", **members: Any) -> str:
    return client.start_async_invoke(
        modelId=MODEL,
        modelInput={"taskType": "TEXT_VIDEO", "textToVideoParams": {"text": text}},
        outputDataConfig=OUTPUT,
        **members,
    )["invocationArn"]


def status_of(client: Any, arn: str) -> str:
    return client.get_async_invoke(invocationArn=arn)["status"]


def poll(client: Any, arn: str) -> list[str]:
    """What a client that waits for the invocation sees, until it ends."""
    seen: list[str] = []
    for _ in range(10):
        status = status_of(client, arn)
        seen.append(status)
        if status not in RUNNING:
            return seen
    raise AssertionError(f"the invocation never ended: {seen}")


@contextmanager
def directed(server_url: str, directive: str) -> Iterator[Any]:
    """A Bedrock Runtime client that carries the directive in a header of every request."""
    client = boto("bedrock-runtime", server_url)

    def add(request: Any, **kwargs: Any) -> None:
        request.headers["x-stuntllm"] = directive

    for operation in OPERATIONS:
        client.meta.events.register_first(f"before-sign.bedrock-runtime.{operation}", add)
    try:
        yield client
    finally:
        client.close()


def test_an_invocation_is_started_and_completes(bedrock: Any) -> None:
    started = bedrock.start_async_invoke(
        modelId=MODEL,
        modelInput={"taskType": "TEXT_VIDEO", "textToVideoParams": {"text": "A cat walking"}},
        outputDataConfig=OUTPUT,
        clientRequestToken="t-1",
    )
    arn = started["invocationArn"]
    assert ARN.fullmatch(arn)
    assert started["ResponseMetadata"]["HTTPStatusCode"] == 200
    invocation = bedrock.get_async_invoke(invocationArn=arn)
    assert invocation["status"] == "Completed"
    assert (invocation["invocationArn"], invocation["clientRequestToken"]) == (arn, "t-1")
    assert MODEL_ARN.fullmatch(invocation["modelArn"])
    assert invocation["outputDataConfig"] == OUTPUT
    assert "failureMessage" not in invocation
    for member in ("submitTime", "lastModifiedTime", "endTime"):
        assert isinstance(invocation[member], datetime), member
    assert invocation["submitTime"] <= invocation["lastModifiedTime"] == invocation["endTime"]


def test_a_marker_in_the_model_input_sets_the_course(bedrock: Any) -> None:
    arn = start(bedrock, "A cat walking [[stuntllm:job=pending, polls=2]]")
    assert poll(bedrock, arn) == ["InProgress", "InProgress", "Completed"]


def test_polling_finds_a_pending_invocation_in_progress_for_the_polls_asked(
    server_url: str,
) -> None:
    # The directive in the URL's path prefix reaches every request of this client.
    client = boto("bedrock-runtime", f"{server_url}/stuntllm=job=pending,polls=2")
    try:
        assert poll(client, start(client)) == ["InProgress", "InProgress", "Completed"]
    finally:
        client.close()


def test_a_directive_on_one_lookup_decides_what_that_lookup_finds(
    bedrock: Any, server_url: str
) -> None:
    with directed(server_url, "job=pending, polls=50") as pending:
        arn = start(pending)
    assert status_of(bedrock, arn) == "InProgress"
    with directed(server_url, "job=complete") as finishing:
        assert status_of(finishing, arn) == "Completed"
    assert status_of(bedrock, arn) == "Completed"


def test_an_invocation_can_fail_and_time_out(bedrock: Any, server_url: str) -> None:
    with directed(server_url, "job=fail, job_error=No capacity.") as failing:
        arn = start(failing)
    failed = bedrock.get_async_invoke(invocationArn=arn)
    assert (failed["status"], failed["failureMessage"]) == ("Failed", "No capacity.")
    assert isinstance(failed["endTime"], datetime)
    with directed(server_url, "job=expire") as expiring:
        arn = start(expiring)
    timed_out = bedrock.get_async_invoke(invocationArn=arn)
    assert timed_out["status"] == "Failed"
    assert timed_out["failureMessage"] == "The asynchronous invocation timed out."


def test_invocations_are_listed_newest_first(bedrock: Any) -> None:
    arns = [start(bedrock, clientRequestToken=f"t-{number}") for number in range(3)]
    page = bedrock.list_async_invokes(maxResults=2)
    assert [item["invocationArn"] for item in page["asyncInvokeSummaries"]] == arns[:0:-1]
    rest = bedrock.list_async_invokes(maxResults=2, nextToken=page["nextToken"])
    assert [item["invocationArn"] for item in rest["asyncInvokeSummaries"]] == arns[:1]
    assert "nextToken" not in rest
    oldest_first = bedrock.list_async_invokes(sortOrder="Ascending")
    assert [item["invocationArn"] for item in oldest_first["asyncInvokeSummaries"]] == arns
    done = bedrock.list_async_invokes(statusEquals="Completed")
    assert len(done["asyncInvokeSummaries"]) == 3
    none = bedrock.list_async_invokes(statusEquals="InProgress")
    assert none["asyncInvokeSummaries"] == []


def test_an_invocation_the_mock_never_started_is_refused(bedrock: Any) -> None:
    for unknown in (
        "arn:aws:bedrock:us-east-1:000000000000:async-invoke/000000000000",
        "000000000000",
    ):
        with pytest.raises(botocore.exceptions.ClientError) as caught:
            bedrock.get_async_invoke(invocationArn=unknown)
        assert _error_of(caught.value) == ("ValidationException", 400), unknown


def test_every_key_is_a_member_the_service_model_lists(bedrock: Any, server_url: str) -> None:
    """The mock names no member the service model does not, and names every required one."""
    from botocore.loaders import Loader

    shapes = Loader().load_service_model("bedrock-runtime", "service-2")["shapes"]
    arn = start(bedrock, clientRequestToken="t-1")
    _fits(shapes["GetAsyncInvokeResponse"], bedrock.get_async_invoke(invocationArn=arn))
    page = bedrock.list_async_invokes()
    _fits(shapes["ListAsyncInvokesResponse"], page)
    for summary in page["asyncInvokeSummaries"]:
        _fits(shapes["AsyncInvokeSummary"], summary)
    with directed(server_url, "job=fail") as failing:
        _fits(shapes["StartAsyncInvokeResponse"], {"invocationArn": start(failing)})


def _fits(shape: dict[str, Any], response: dict[str, Any]) -> None:
    members = set(shape["members"])
    assert not set(response) - members - {"ResponseMetadata"}, set(response) - members
    assert set(shape.get("required", [])) <= set(response), shape.get("required")


def _error_of(error: botocore.exceptions.ClientError) -> tuple[str, int]:
    return (
        error.response["Error"]["Code"],
        error.response["ResponseMetadata"]["HTTPStatusCode"],
    )


def test_a_fault_on_a_route_leaves_no_invocation_behind(bedrock: Any, server_url: str) -> None:
    with (
        directed(server_url, "fault=429") as limited,
        pytest.raises(botocore.exceptions.ClientError) as caught,
    ):
        start(limited)
    assert _error_of(caught.value) == ("ThrottlingException", 429)
    assert bedrock.list_async_invokes()["asyncInvokeSummaries"] == []
    arn = start(bedrock)
    with (
        directed(server_url, "fault=429") as limited,
        pytest.raises(botocore.exceptions.ClientError) as caught,
    ):
        limited.get_async_invoke(invocationArn=arn)
    assert _error_of(caught.value) == ("ThrottlingException", 429)
    # The fault did not move the invocation: it is still there, still to be completed.
    assert status_of(bedrock, arn) == "Completed"


def test_a_start_that_lacks_a_member_is_refused(http: httpx.Client, signed: dict[str, str]) -> None:
    whole = {
        "modelId": MODEL,
        "modelInput": {"taskType": "TEXT_VIDEO"},
        "outputDataConfig": OUTPUT,
    }
    for member in ("modelId", "modelInput", "outputDataConfig"):
        response = http.post(
            "/async-invoke",
            json={key: value for key, value in whole.items() if key != member},
            headers=signed,
        )
        assert response.status_code == 400, member
        assert response.headers["x-amzn-errortype"] == "ValidationException"
        assert member in response.json()["message"]


def test_a_request_without_a_sigv4_header_is_refused(http: httpx.Client) -> None:
    response = http.get("/async-invoke", headers={"Authorization": "Bearer not-sigv4"})
    assert (response.status_code, response.headers["x-amzn-errortype"]) == (
        403,
        "AccessDeniedException",
    )


def test_the_log_keeps_no_usage_and_no_credential(bedrock: Any, http: httpx.Client) -> None:
    arn = start(bedrock)
    bedrock.get_async_invoke(invocationArn=arn)
    entries = [
        entry
        for entry in http.get("/stuntllm/requests").json()["requests"]
        if entry["protocol"] == "bedrock_async_invoke"
    ]
    assert [
        (
            entry["method"],
            entry["path"],
            entry["status"],
            entry["usage"],
            entry["headers"]["authorization"],
        )
        for entry in entries
    ] == [
        ("POST", "/async-invoke", 200, None, REDACTED),
        ("GET", f"/async-invoke/{arn}", 200, None, REDACTED),
    ]


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = boto("bedrock-runtime", f"{server_url}/gw/dep-a")
    try:
        client.list_async_invokes()
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"label": "gw/dep-a"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["status"]) == (
        "gw/dep-a",
        "bedrock_async_invoke",
        200,
    )
