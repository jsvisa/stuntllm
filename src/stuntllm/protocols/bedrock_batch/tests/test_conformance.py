"""boto3 as the client of the model invocation jobs API: an answer is right only if the AWS SDK
parses it."""

import json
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

ROLE = "arn:aws:iam::123456789012:role/service-role"
MODEL = "anthropic.claude-test-v1:0"
ARN = re.compile(r"arn:aws:bedrock:us-east-1:[0-9]{12}:model-invocation-job/[a-z0-9]{12}")
RUNNING = ("Submitted", "Validating", "Scheduled", "InProgress")
"""The statuses after which a client that waits for a job keeps polling."""

OPERATIONS = (
    "CreateModelInvocationJob",
    "GetModelInvocationJob",
    "StopModelInvocationJob",
    "ListModelInvocationJobs",
)


def definition(name: str, **members: Any) -> dict[str, Any]:
    return {
        "jobName": name,
        "roleArn": ROLE,
        "modelId": MODEL,
        "inputDataConfig": {"s3InputDataConfig": {"s3Uri": "s3://example-bucket/input/"}},
        "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://example-bucket/output/"}},
        **members,
    }


def create(client: Any, name: str = "nightly-summaries", **members: Any) -> str:
    return client.create_model_invocation_job(**definition(name, **members))["jobArn"]


def status_of(client: Any, arn: str) -> str:
    return client.get_model_invocation_job(jobIdentifier=arn)["status"]


def poll(client: Any, arn: str) -> list[str]:
    """What a client that waits for the job sees, until it ends."""
    seen: list[str] = []
    for _ in range(10):
        status = status_of(client, arn)
        seen.append(status)
        if status not in RUNNING:
            return seen
    raise AssertionError(f"the job never ended: {seen}")


@contextmanager
def directed(server_url: str, directive: str) -> Iterator[Any]:
    """A Bedrock client that carries the directive in a header of every request it signs."""
    client = boto("bedrock", server_url)

    def add(request: Any, **kwargs: Any) -> None:
        request.headers["x-stuntllm"] = directive

    for operation in OPERATIONS:
        client.meta.events.register_first(f"before-sign.bedrock.{operation}", add)
    try:
        yield client
    finally:
        client.close()


def test_a_job_is_created_and_completes(bedrock_control: Any) -> None:
    created = bedrock_control.create_model_invocation_job(
        **definition("a", clientRequestToken="t-1")
    )
    arn = created["jobArn"]
    assert ARN.fullmatch(arn)
    assert created["ResponseMetadata"]["HTTPStatusCode"] == 200
    job = bedrock_control.get_model_invocation_job(jobIdentifier=arn)
    assert job["status"] == "Completed"
    assert (job["jobArn"], job["jobName"], job["clientRequestToken"]) == (arn, "a", "t-1")
    assert (job["modelId"], job["roleArn"]) == (MODEL, ROLE)
    assert job["inputDataConfig"] == {"s3InputDataConfig": {"s3Uri": "s3://example-bucket/input/"}}
    assert job["outputDataConfig"] == {
        "s3OutputDataConfig": {"s3Uri": "s3://example-bucket/output/"}
    }
    for member in ("submitTime", "lastModifiedTime", "endTime"):
        assert isinstance(job[member], datetime), member
    assert job["submitTime"] <= job["lastModifiedTime"] == job["endTime"]
    assert (
        job["totalRecordCount"],
        job["processedRecordCount"],
        job["successRecordCount"],
        job["errorRecordCount"],
    ) == (1, 1, 1, 0)


def test_a_job_is_looked_up_by_its_id_alone(bedrock_control: Any) -> None:
    arn = create(bedrock_control)
    job = bedrock_control.get_model_invocation_job(jobIdentifier=arn.rsplit("/", 1)[-1])
    assert job["jobArn"] == arn


def test_polling_finds_a_pending_job_in_progress_for_the_polls_asked(server_url: str) -> None:
    # The directive in the URL's path prefix reaches every request of this client.
    client = boto("bedrock", f"{server_url}/stuntllm=job=pending,polls=2")
    try:
        arn = create(client, "pending")
        assert poll(client, arn) == ["InProgress", "InProgress", "Completed"]
    finally:
        client.close()


def test_a_directive_on_one_lookup_decides_what_that_lookup_finds(
    bedrock_control: Any, server_url: str
) -> None:
    with directed(server_url, "job=pending, polls=50") as pending:
        arn = create(pending, "pending")
    assert status_of(bedrock_control, arn) == "InProgress"
    with directed(server_url, "job=complete") as finishing:
        assert status_of(finishing, arn) == "Completed"
    assert status_of(bedrock_control, arn) == "Completed"


def test_a_job_can_fail_expire_and_be_stopped(bedrock_control: Any, server_url: str) -> None:
    with directed(server_url, json.dumps({"job": "fail", "job_error": "No capacity."})) as failing:
        arn = create(failing, "failing")
    failed = bedrock_control.get_model_invocation_job(jobIdentifier=arn)
    assert (failed["status"], failed["message"]) == ("Failed", "No capacity.")
    assert (failed["processedRecordCount"], failed["errorRecordCount"]) == (1, 1)
    with directed(server_url, "job=expire") as expiring:
        arn = create(expiring, "expiring")
    expired = bedrock_control.get_model_invocation_job(jobIdentifier=arn)
    assert (expired["status"], expired["totalRecordCount"], expired["processedRecordCount"]) == (
        "Expired",
        1,
        0,
    )
    with directed(server_url, "job=pending, polls=50") as pending:
        arn = create(pending, "pending")
    stopped = bedrock_control.stop_model_invocation_job(jobIdentifier=arn)
    assert stopped["ResponseMetadata"]["HTTPStatusCode"] == 200
    assert [key for key in stopped if key != "ResponseMetadata"] == []
    job = bedrock_control.get_model_invocation_job(jobIdentifier=arn)
    assert (job["status"], job["endTime"] is not None) == ("Stopped", True)
    with pytest.raises(botocore.exceptions.ClientError) as caught:
        bedrock_control.stop_model_invocation_job(jobIdentifier=arn)
    assert _error_of(caught.value) == ("ValidationException", 400)


def test_jobs_are_listed_newest_first(bedrock_control: Any) -> None:
    arns = [create(bedrock_control, f"job-{number}") for number in range(3)]
    page = bedrock_control.list_model_invocation_jobs(maxResults=2)
    assert [job["jobArn"] for job in page["invocationJobSummaries"]] == arns[:0:-1]
    rest = bedrock_control.list_model_invocation_jobs(maxResults=2, nextToken=page["nextToken"])
    assert [job["jobArn"] for job in rest["invocationJobSummaries"]] == arns[:1]
    assert "nextToken" not in rest
    oldest_first = bedrock_control.list_model_invocation_jobs(sortOrder="Ascending")
    assert [job["jobArn"] for job in oldest_first["invocationJobSummaries"]] == arns
    one = bedrock_control.list_model_invocation_jobs(nameContains="job-1")
    assert [job["jobArn"] for job in one["invocationJobSummaries"]] == [arns[1]]
    done = bedrock_control.list_model_invocation_jobs(statusEquals="Completed")
    assert len(done["invocationJobSummaries"]) == 3
    none = bedrock_control.list_model_invocation_jobs(statusEquals="Scheduled")
    assert none["invocationJobSummaries"] == []


def test_an_unknown_job_is_not_found(bedrock_control: Any) -> None:
    unknown = "arn:aws:bedrock:us-east-1:000000000000:model-invocation-job/000000000000"
    for operation in ("get_model_invocation_job", "stop_model_invocation_job"):
        with pytest.raises(botocore.exceptions.ClientError) as caught:
            getattr(bedrock_control, operation)(jobIdentifier=unknown)
        assert _error_of(caught.value) == ("ResourceNotFoundException", 404), operation


def test_every_key_is_a_member_the_service_model_lists(bedrock_control: Any) -> None:
    """The mock names no member the service model does not, and names every required one."""
    from botocore.loaders import Loader

    shapes = Loader().load_service_model("bedrock", "service-2")["shapes"]
    arn = create(bedrock_control, clientRequestToken="t-1", timeoutDurationInHours=24)
    _fits(shapes["CreateModelInvocationJobResponse"], {"jobArn": arn})
    _fits(
        shapes["GetModelInvocationJobResponse"],
        bedrock_control.get_model_invocation_job(jobIdentifier=arn),
    )
    page = bedrock_control.list_model_invocation_jobs()
    _fits(shapes["ListModelInvocationJobsResponse"], page)
    for summary in page["invocationJobSummaries"]:
        _fits(shapes["ModelInvocationJobSummary"], summary)


def _fits(shape: dict[str, Any], response: dict[str, Any]) -> None:
    members = set(shape["members"])
    assert not set(response) - members - {"ResponseMetadata"}, set(response) - members
    assert set(shape.get("required", [])) <= set(response), shape.get("required")


def _error_of(error: botocore.exceptions.ClientError) -> tuple[str, int]:
    return (
        error.response["Error"]["Code"],
        error.response["ResponseMetadata"]["HTTPStatusCode"],
    )


def test_a_fault_on_a_job_route(bedrock_control: Any, server_url: str) -> None:
    arn = create(bedrock_control)
    with (
        directed(server_url, "fault=429") as limited,
        pytest.raises(botocore.exceptions.ClientError) as caught,
    ):
        limited.get_model_invocation_job(jobIdentifier=arn)
    assert _error_of(caught.value) == ("ThrottlingException", 429)
    # The fault did not move the job: it is still there, still to be completed.
    assert status_of(bedrock_control, arn) == "Completed"


def test_a_create_that_lacks_a_member_is_refused(
    http: httpx.Client, signed: dict[str, str]
) -> None:
    for member in ("jobName", "roleArn", "modelId", "inputDataConfig", "outputDataConfig"):
        response = http.post(
            "/model-invocation-job",
            json={key: value for key, value in definition("a").items() if key != member},
            headers=signed,
        )
        assert response.status_code == 400, member
        assert response.headers["x-amzn-errortype"] == "ValidationException"
        assert member in response.json()["message"]


def test_a_request_without_a_sigv4_header_is_refused(http: httpx.Client) -> None:
    response = http.get("/model-invocation-jobs", headers={"Authorization": "Bearer not-sigv4"})
    assert (response.status_code, response.headers["x-amzn-errortype"]) == (
        403,
        "AccessDeniedException",
    )


def test_the_log_keeps_no_usage_and_no_credential_for_a_job(
    bedrock_control: Any, http: httpx.Client
) -> None:
    arn = create(bedrock_control)
    bedrock_control.get_model_invocation_job(jobIdentifier=arn)
    entries = [
        entry
        for entry in http.get("/stuntllm/requests").json()["requests"]
        if entry["protocol"] == "bedrock_batch"
    ]
    assert [
        (entry["method"], entry["status"], entry["usage"], entry["headers"]["authorization"])
        for entry in entries
    ] == [
        ("POST", 200, None, REDACTED),
        ("GET", 200, None, REDACTED),
    ]


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = boto("bedrock", f"{server_url}/gw/dep-a")
    try:
        client.list_model_invocation_jobs()
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"label": "gw/dep-a"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["status"]) == (
        "gw/dep-a",
        "bedrock_batch",
        200,
    )
