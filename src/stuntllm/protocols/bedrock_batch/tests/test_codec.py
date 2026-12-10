"""bedrock_batch.codec: model invocation jobs read and written, without a server."""

import json
import uuid
from typing import Any

import pytest

from stuntllm.core.directives import Directive, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import JobBoard
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_batch.codec import (
    FAILED_MESSAGE,
    BedrockBatchCodec,
    JobRequest,
)
from stuntllm.protocols.bedrock_runtime.invocations import ACCOUNT, ListRequest
from stuntllm.tests.helpers import counter

NOW = 1_700_000_000
SUBMITTED = "2023-11-14T22:13:20Z"
A_SECOND_LATER = "2023-11-14T22:13:21Z"
DAY = 24 * 3600
ROLE = "arn:aws:iam::123456789012:role/service-role"
MODEL = "anthropic.claude-test-v1:0"
INPUT = {"s3InputDataConfig": {"s3Uri": "s3://example-bucket/input/"}}
OUTPUT = {"s3OutputDataConfig": {"s3Uri": "s3://example-bucket/output/"}}
SIGNED = (
    (
        "authorization",
        "AWS4-HMAC-SHA256 Credential=testing/20261210/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "0" * 64,
    ),
)
"""An `Authorization` header in SigV4's form, signed for the us-east-1 region."""


class Clock:
    def __init__(self, now: int = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return float(self.now)


def make() -> tuple[BedrockBatchCodec, Clock]:
    """A codec whose clock stands still and whose job ids count: 000000000001, 000000000002."""
    clock = Clock()
    numbers = iter(range(1, 1000))

    def token() -> str:
        return f"{next(numbers):012x}"

    return BedrockBatchCodec(JobBoard(clock=clock, wall=clock, token=token)), clock


CODEC, _ = make()


def definition(**members: Any) -> dict[str, Any]:
    """The body of a create request, as the service model requires it."""
    return {
        "jobName": "nightly-summaries",
        "roleArn": ROLE,
        "modelId": MODEL,
        "inputDataConfig": INPUT,
        "outputDataConfig": OUTPUT,
        **members,
    }


def incoming(
    operation: str,
    body: object = None,
    *,
    job: str = "",
    headers: tuple[tuple[str, str], ...] = SIGNED,
    **query: str,
) -> IncomingRequest:
    """A request to one operation, as the codec sees it once routed: `job` is the
    `jobIdentifier` in the path, anything else in the query."""
    route: Route = next(item for item in CODEC.routes() if item.operation == operation)
    params = {"jobIdentifier": job} if job else {}
    raw = b"" if body is None else json.dumps(body).encode()
    return IncomingRequest(
        route.method, route.path, operation, params, tuple(query.items()), headers, raw
    )


def plan_of(
    codec: BedrockBatchCodec, request: IncomingRequest, directive: Any = None
) -> ResponsePlan:
    resolved = Directive() if directive is None else parse_directive(directive)
    return build_plan(resolved, codec.parse(request), token=counter(), now=NOW)


def answer(codec: BedrockBatchCodec, request: IncomingRequest, directive: Any = None) -> Response:
    return codec.encode(plan_of(codec, request, directive))


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def create(codec: BedrockBatchCodec, directive: Any = None, **members: Any) -> dict[str, Any]:
    return body_of(answer(codec, incoming("create", definition(**members)), directive))


def lookup(codec: BedrockBatchCodec, job: dict[str, Any], directive: Any = None) -> dict[str, Any]:
    return body_of(answer(codec, incoming("retrieve", job=job["jobArn"]), directive))


def statuses(codec: BedrockBatchCodec, job: dict[str, Any], looks: int = 6) -> list[str]:
    """What `looks` lookups in a row find."""
    return [lookup(codec, job)["status"] for _ in range(looks)]


def summaries(codec: BedrockBatchCodec, **query: str) -> list[dict[str, Any]]:
    return body_of(answer(codec, incoming("list", **query)))["invocationJobSummaries"]


def arns(codec: BedrockBatchCodec, **query: str) -> list[str]:
    return [job["jobArn"] for job in summaries(codec, **query)]


# --- routes and parsing ---


def test_routes() -> None:
    assert [(route.method, route.path) for route in CODEC.routes()] == [
        ("POST", "/model-invocation-job"),
        ("GET", "/model-invocation-jobs"),
        ("GET", "/model-invocation-job/{jobIdentifier...}"),
        ("POST", "/model-invocation-job/{jobIdentifier...}/stop"),
    ]
    assert CODEC.name == "bedrock_batch"


def test_a_create_is_read_into_its_definition() -> None:
    described = CODEC.parse(incoming("create", definition(clientRequestToken="token-1", tags=[])))
    assert isinstance(described, JobRequest)
    assert (described.carries_tokens, described.model, described.region) == (
        False,
        MODEL,
        "us-east-1",
    )
    assert described.job == definition(clientRequestToken="token-1")


def test_a_create_needs_every_required_member() -> None:
    for key in ("jobName", "roleArn", "modelId", "inputDataConfig", "outputDataConfig"):
        with pytest.raises(RefusedError, match=key) as caught:
            CODEC.parse(incoming("create", {**definition(), key: None}))
        assert caught.value.kind is ErrorKind.INVALID_REQUEST
    for body in (None, [], "a job"):
        with pytest.raises(RefusedError, match="must be a JSON object"):
            CODEC.parse(incoming("create", body))
    with pytest.raises(RefusedError, match="outputDataConfig must be an object"):
        CODEC.parse(incoming("create", {**definition(), "outputDataConfig": "s3://bucket/out"}))


def test_a_request_without_a_sigv4_header_is_refused() -> None:
    for headers in ((), (("authorization", "Bearer not-sigv4"),)):
        with pytest.raises(RefusedError) as caught:
            CODEC.parse(incoming("create", definition(), headers=headers))
        assert caught.value.kind is ErrorKind.UNAUTHORIZED


def test_the_arn_names_the_region_the_signature_names() -> None:
    signed = (
        (
            "authorization",
            "AWS4-HMAC-SHA256 Credential=testing/20261210/eu-west-3/bedrock/aws4_request, "
            "SignedHeaders=host, Signature=" + "0" * 64,
        ),
    )
    codec, _ = make()
    created = body_of(answer(codec, incoming("create", definition(), headers=signed)))
    assert created == {
        "jobArn": f"arn:aws:bedrock:eu-west-3:{ACCOUNT}:model-invocation-job/000000000001"
    }


def test_a_list_is_read_into_its_filters_and_its_page() -> None:
    described = CODEC.parse(
        incoming(
            "list",
            maxResults="5",
            nextToken="page-10",
            statusEquals="Completed",
            nameContains="nightly",
            sortOrder="Ascending",
            submitTimeAfter=SUBMITTED,
            submitTimeBefore=A_SECOND_LATER,
        )
    )
    assert isinstance(described, ListRequest)
    assert (
        described.limit,
        described.token,
        described.status,
        described.name,
        described.ascending,
        described.after,
        described.before,
    ) == (5, "page-10", "Completed", "nightly", True, NOW, NOW + 1)
    plain = CODEC.parse(incoming("list", maxResults="5000"))
    assert isinstance(plain, ListRequest)
    assert (plain.limit, plain.token, plain.ascending, plain.after, plain.before) == (
        100,
        "",
        False,
        None,
        None,
    )


def test_a_page_token_the_mock_never_gave_is_refused() -> None:
    with pytest.raises(RefusedError, match="nextToken 'nope' is not one this mock gave"):
        CODEC.parse(incoming("list", nextToken="nope"))
    with pytest.raises(RefusedError, match="submitTimeAfter must be an ISO 8601 time"):
        CODEC.parse(incoming("list", submitTimeAfter="yesterday"))


# --- one job: the states a client sees, in order ---


def test_a_job_ends_on_the_first_request_that_asks_for_it() -> None:
    codec, _ = make()
    created = create(codec, clientRequestToken="token-1")
    assert created == {
        "jobArn": f"arn:aws:bedrock:us-east-1:{ACCOUNT}:model-invocation-job/000000000001"
    }
    response = answer(codec, incoming("retrieve", job=created["jobArn"]))
    assert body_of(response) == {
        "jobArn": created["jobArn"],
        "jobName": "nightly-summaries",
        "clientRequestToken": "token-1",
        "modelId": MODEL,
        "roleArn": ROLE,
        "status": "Completed",
        "submitTime": SUBMITTED,
        "lastModifiedTime": SUBMITTED,
        "endTime": SUBMITTED,
        "inputDataConfig": INPUT,
        "outputDataConfig": OUTPUT,
        "totalRecordCount": 1,
        "processedRecordCount": 1,
        "successRecordCount": 1,
        "errorRecordCount": 0,
    }
    headers = dict(response.headers)
    assert headers["content-type"] == "application/json"
    assert uuid.UUID(headers["x-amzn-requestid"])


def test_a_job_is_found_by_its_id_alone_and_by_its_arn() -> None:
    codec, _ = make()
    created = create(codec)
    identifier = created["jobArn"].rsplit("/", 1)[-1]
    assert lookup(codec, {"jobArn": identifier})["jobArn"] == created["jobArn"]
    assert lookup(codec, created)["status"] == "Completed"


def test_pending_keeps_a_job_in_progress_for_the_polls_asked() -> None:
    codec, _ = make()
    # The directive on the request that creates the job sets its course.
    job = create(codec, {"job": "pending", "polls": 2})
    assert statuses(codec, job, 4) == ["InProgress", "InProgress", "Completed", "Completed"]
    # So does a directive on a lookup.
    codec, _ = make()
    job = create(codec)
    assert lookup(codec, job, {"job": "pending", "polls": 2})["status"] == "InProgress"
    assert statuses(codec, job, 3) == ["InProgress", "Completed", "Completed"]


def test_pending_keeps_a_job_in_progress_until_its_time_has_come() -> None:
    codec, clock = make()
    job = create(codec, {"job": "pending", "pending_ms": 5000})
    assert statuses(codec, job, 3) == ["InProgress"] * 3
    clock.now += 5
    assert statuses(codec, job, 2) == ["Completed"] * 2


def test_a_job_heading_to_fail_fails_once_its_polls_are_spent() -> None:
    codec, _ = make()
    job = create(codec, {"job": "fail", "polls": 1})
    assert statuses(codec, job, 3) == ["InProgress", "Failed", "Failed"]


def test_a_directive_on_a_lookup_sets_the_course_again() -> None:
    codec, _ = make()
    job = create(codec, {"job": "pending", "polls": 50})
    assert statuses(codec, job, 2) == ["InProgress"] * 2
    assert lookup(codec, job, {"job": "complete"})["status"] == "Completed"
    # Asking again for the course a job already has does not restart its polls.
    job = create(codec, {"job": "pending", "polls": 2})
    assert [lookup(codec, job, {"job": "pending", "polls": 2})["status"] for _ in range(3)] == [
        "InProgress",
        "InProgress",
        "Completed",
    ]


def test_a_failed_job_says_what_the_test_told_it_to() -> None:
    codec, _ = make()
    job = create(codec, {"job": "fail", "job_error": "The model could not be reached."})
    failed = lookup(codec, job)
    assert (failed["status"], failed["message"]) == ("Failed", "The model could not be reached.")
    assert _counts(failed) == (1, 1, 0, 1)
    job = create(codec, {"job": "fail"})
    assert lookup(codec, job)["message"] == FAILED_MESSAGE


def _counts(job: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        job["totalRecordCount"],
        job["processedRecordCount"],
        job["successRecordCount"],
        job["errorRecordCount"],
    )


def test_an_expired_job_by_a_directive() -> None:
    codec, _ = make()
    job = create(codec, {"job": "pending", "polls": 50})
    running = lookup(codec, job)
    assert (running["status"], _counts(running)) == ("InProgress", (0, 0, 0, 0))
    assert "endTime" not in running
    expired = lookup(codec, job, {"job": "expire"})
    assert (expired["status"], _counts(expired)) == ("Expired", (1, 0, 0, 0))
    assert expired["endTime"] == SUBMITTED


def test_an_expired_job_by_time() -> None:
    """A job that names `timeoutDurationInHours` expires, still unfinished, when that is up."""
    codec, clock = make()
    job = create(codec, {"job": "pending", "polls": 50}, timeoutDurationInHours=48)
    running = lookup(codec, job)
    assert (running["status"], running["timeoutDurationInHours"]) == ("InProgress", 48)
    assert running["jobExpirationTime"] == "2023-11-16T22:13:20Z"
    clock.now += 2 * DAY
    expired = lookup(codec, job)
    assert (expired["status"], expired["endTime"]) == ("Expired", "2023-11-16T22:13:20Z")


def test_a_stop_is_seen_stopped_on_the_next_lookup() -> None:
    codec, _ = make()
    job = create(codec, {"job": "pending", "polls": 50})
    stopped = answer(codec, incoming("stop", job=job["jobArn"]))
    assert (stopped.status, stopped.body) == (200, b"{}")
    ended = lookup(codec, job)
    assert (ended["status"], _counts(ended), ended["endTime"]) == (
        "Stopped",
        (1, 0, 0, 0),
        SUBMITTED,
    )
    assert statuses(codec, job, 2) == ["Stopped"] * 2


def test_a_stop_beats_a_directive_that_keeps_the_job_pending() -> None:
    codec, _ = make()
    job = create(codec, {"job": "pending", "polls": 50})
    assert lookup(codec, job)["status"] == "InProgress"
    answer(codec, incoming("stop", job=job["jobArn"]))
    assert lookup(codec, job, {"job": "complete"})["status"] == "Stopped"


def test_a_job_that_has_ended_cannot_be_stopped() -> None:
    codec, _ = make()
    for ended in ("Completed", "Stopped"):
        job = create(codec, {"job": "pending", "polls": 50})
        if ended == "Completed":
            lookup(codec, job, {"job": "complete"})
        else:
            answer(codec, incoming("stop", job=job["jobArn"]))
            lookup(codec, job)
        again = answer(codec, incoming("stop", job=job["jobArn"]))
        assert again.status == 400
        assert dict(again.headers)["x-amzn-errortype"] == "ValidationException"
        assert body_of(again)["message"] == (
            f"Job {job['jobArn']} is in status {ended} and can no longer be stopped."
        )


def test_a_job_the_mock_never_made_is_not_found() -> None:
    for operation in ("retrieve", "stop"):
        missing = answer(CODEC, incoming(operation, job="000000000000"))
        assert missing.status == 404, operation
        assert dict(missing.headers)["x-amzn-errortype"] == "ResourceNotFoundException"
        assert body_of(missing)["message"] == (
            "The specified model invocation job '000000000000' does not exist."
        )


def test_the_same_client_request_token_makes_one_job() -> None:
    codec, _ = make()
    first = create(codec, clientRequestToken="token-1")
    again = create(codec, clientRequestToken="token-1", jobName="another-name")
    other = create(codec, clientRequestToken="token-2")
    assert again == first
    assert other["jobArn"] != first["jobArn"]
    assert len(codec.jobs) == 2
    # It is the first job, by its first name.
    assert lookup(codec, first)["jobName"] == "nightly-summaries"


def test_what_a_job_leaves_out_when_it_has_nothing_to_say() -> None:
    codec, _ = make()
    job = lookup(codec, create(codec))
    for member in ("message", "vpcConfig", "timeoutDurationInHours", "jobExpirationTime"):
        assert member not in job, member
    full = lookup(codec, create(codec, vpcConfig={}, modelInvocationType="Converse"))
    assert (full["vpcConfig"], full["modelInvocationType"]) == ({}, "Converse")


# --- the list ---


def test_the_list_is_newest_first_and_pages_by_token() -> None:
    codec, _ = make()
    made = [create(codec)["jobArn"] for _ in range(3)]
    page = body_of(answer(codec, incoming("list")))
    assert [job["jobArn"] for job in page["invocationJobSummaries"]] == made[::-1]
    assert "nextToken" not in page
    page = body_of(answer(codec, incoming("list", maxResults="2")))
    assert [job["jobArn"] for job in page["invocationJobSummaries"]] == made[:0:-1]
    assert page["nextToken"] == "page-2"
    rest = body_of(answer(codec, incoming("list", maxResults="2", nextToken="page-2")))
    assert [job["jobArn"] for job in rest["invocationJobSummaries"]] == made[:1]
    assert "nextToken" not in rest
    assert arns(codec, sortOrder="Ascending") == made


def test_the_list_filters_by_status_name_and_submission_time() -> None:
    codec, clock = make()
    first = create(codec, jobName="first-job")
    clock.now += 10
    running = create(codec, {"job": "pending", "polls": 50}, jobName="running-job")
    failed = create(codec, {"job": "fail"}, jobName="failed-job")
    plain = create(codec, jobName="plain-job")
    newest_first = [plain, failed, running, first]
    assert arns(codec) == [job["jobArn"] for job in newest_first]
    assert arns(codec, statusEquals="Completed") == [plain["jobArn"], first["jobArn"]]
    assert arns(codec, statusEquals="InProgress") == [running["jobArn"]]
    assert arns(codec, statusEquals="Failed") == [failed["jobArn"]]
    assert arns(codec, statusEquals="Submitted") == []
    assert arns(codec, nameContains="ob") == [job["jobArn"] for job in newest_first]
    assert arns(codec, nameContains="first") == [first["jobArn"]]
    assert arns(codec, nameContains="first", statusEquals="InProgress") == []
    assert arns(codec, submitTimeAfter=SUBMITTED) == [job["jobArn"] for job in newest_first]
    assert arns(codec, submitTimeAfter=A_SECOND_LATER) == [
        job["jobArn"] for job in newest_first[:3]
    ]
    assert arns(codec, submitTimeBefore=SUBMITTED) == [first["jobArn"]]


def test_the_list_looks_at_every_job_so_that_a_directive_or_time_moves_them() -> None:
    codec, _ = make()
    create(codec)
    create(codec, {"job": "pending", "polls": 50})
    create(codec, {"job": "fail"})
    assert [job["status"] for job in summaries(codec)] == ["Failed", "InProgress", "Completed"]


def test_reset_forgets_every_job_and_every_token() -> None:
    codec, _ = make()
    first = create(codec, clientRequestToken="token-1")
    assert len(codec.jobs) == 1
    codec.reset()
    assert (len(codec.jobs), arns(codec)) == (0, [])
    # The token makes a new job instead of finding the old one.
    again = create(codec, clientRequestToken="token-1")
    assert again["jobArn"] != first["jobArn"]
    assert (len(codec.jobs), arns(codec)) == (1, [again["jobArn"]])


# --- errors ---


def test_errors_are_in_bedrocks_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "7")
    assert dict(limited.headers)["x-amzn-errortype"] == "ThrottlingException"
    assert CODEC.error(ErrorKind.OVERLOADED).status == 503
