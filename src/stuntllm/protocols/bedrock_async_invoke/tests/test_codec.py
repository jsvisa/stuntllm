"""bedrock_async_invoke.codec: asynchronous invocations read and written, without a server."""

import json
import uuid
from typing import Any

import pytest

from stuntllm.core.directives import resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import JobBoard
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.bedrock_async_invoke.codec import (
    FAILED_MESSAGE,
    TIMED_OUT_MESSAGE,
    BedrockAsyncInvokeCodec,
    LookupRequest,
    StartRequest,
)
from stuntllm.protocols.bedrock_runtime.invocations import ACCOUNT, DEFAULT_LIMIT, ListRequest
from stuntllm.tests.helpers import counter

NOW = 1_700_000_000
SUBMITTED = "2023-11-14T22:13:20Z"
A_SECOND_LATER = "2023-11-14T22:13:21Z"
PREFIX = f"arn:aws:bedrock:us-east-1:{ACCOUNT}:async-invoke/"
MODEL = "example.video-test-v1:0"
MODEL_ARN = f"arn:aws:bedrock:us-east-1:{ACCOUNT}:foundation-model/{MODEL}"
INPUT = {"taskType": "TEXT_VIDEO", "textToVideoParams": {"text": "A cat walking"}}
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


def make() -> tuple[BedrockAsyncInvokeCodec, Clock]:
    """A codec whose clock stands still and whose ids count: 000000000001, 000000000002."""
    clock = Clock()
    numbers = iter(range(1, 1000))

    def token() -> str:
        return f"{next(numbers):012x}"

    return BedrockAsyncInvokeCodec(JobBoard(clock=clock, wall=clock, token=token)), clock


CODEC, _ = make()


def definition(**members: Any) -> dict[str, Any]:
    """The body of a start request, as the service model requires it."""
    return {"modelId": MODEL, "modelInput": INPUT, "outputDataConfig": OUTPUT, **members}


def incoming(
    operation: str,
    body: object = None,
    *,
    arn: str = "",
    headers: tuple[tuple[str, str], ...] = SIGNED,
    **query: str,
) -> IncomingRequest:
    """A request to one operation, as the codec sees it once routed: `arn` is the
    `invocationArn` in the path, anything else in the query."""
    route: Route = next(item for item in CODEC.routes() if item.operation == operation)
    params = {"invocationArn": arn} if arn else {}
    raw = b"" if body is None else json.dumps(body).encode()
    return IncomingRequest(
        route.method, route.path, operation, params, tuple(query.items()), headers, raw
    )


def plan_of(
    codec: BedrockAsyncInvokeCodec,
    request: IncomingRequest,
    directive: Any = None,
    marker: str | None = None,
) -> ResponsePlan:
    """The plan the server would build: the directive comes from the body's marker, or from
    the header when the test gives one."""
    described = codec.parse(request)
    if directive is None:
        resolved = resolve_directive(
            body=described.body_markers,
            headers=(("x-stuntllm", marker),) if marker is not None else (),
        )
    else:
        resolved = resolve_directive(headers=(("x-stuntllm", json.dumps(directive)),))
    return build_plan(resolved.directive, described, token=counter(), now=NOW)


def answer(
    codec: BedrockAsyncInvokeCodec,
    request: IncomingRequest,
    directive: Any = None,
    marker: str | None = None,
) -> Response:
    return codec.encode(plan_of(codec, request, directive, marker))


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def start(codec: BedrockAsyncInvokeCodec, directive: Any = None, **members: Any) -> dict[str, Any]:
    return body_of(answer(codec, incoming("start", definition(**members)), directive))


def lookup(
    codec: BedrockAsyncInvokeCodec, invocation: dict[str, Any], directive: Any = None
) -> dict[str, Any]:
    return body_of(answer(codec, incoming("retrieve", arn=invocation["invocationArn"]), directive))


def statuses(
    codec: BedrockAsyncInvokeCodec, invocation: dict[str, Any], looks: int = 6
) -> list[str]:
    """What `looks` lookups in a row find."""
    return [lookup(codec, invocation)["status"] for _ in range(looks)]


def summaries(codec: BedrockAsyncInvokeCodec, **query: str) -> list[dict[str, Any]]:
    return body_of(answer(codec, incoming("list", **query)))["asyncInvokeSummaries"]


def arns(codec: BedrockAsyncInvokeCodec, **query: str) -> list[str]:
    return [item["invocationArn"] for item in summaries(codec, **query)]


# --- routes and parsing ---


def test_routes() -> None:
    assert [(route.method, route.path) for route in CODEC.routes()] == [
        ("POST", "/async-invoke"),
        ("GET", "/async-invoke"),
        ("GET", "/async-invoke/{invocationArn...}"),
    ]
    assert CODEC.name == "bedrock_async_invoke"


def test_a_start_is_read_into_the_invocation() -> None:
    described = CODEC.parse(incoming("start", definition(clientRequestToken="token-1", tags=[])))
    assert isinstance(described, StartRequest)
    assert (described.carries_tokens, described.model, described.region) == (
        False,
        MODEL,
        "us-east-1",
    )
    assert described.invocation == definition(clientRequestToken="token-1")
    assert described.body_markers == (INPUT,)


def test_a_start_needs_every_required_member() -> None:
    for member in ("modelId", "modelInput", "outputDataConfig"):
        with pytest.raises(RefusedError, match=member) as caught:
            CODEC.parse(incoming("start", {**definition(), member: None}))
        assert caught.value.kind is ErrorKind.INVALID_REQUEST
    with pytest.raises(RefusedError, match="modelId"):
        CODEC.parse(incoming("start", {**definition(), "modelId": ""}))
    for body in (None, [], "an invocation"):
        with pytest.raises(RefusedError, match="must be a JSON object"):
            CODEC.parse(incoming("start", body))
    for output in ("s3://example-bucket/output/", {}, {"s3OutputDataConfig": "s3://b/o/"}):
        with pytest.raises(RefusedError, match="must name its s3OutputDataConfig"):
            CODEC.parse(incoming("start", {**definition(), "outputDataConfig": output}))
    # An empty model input is an input.
    assert CODEC.parse(incoming("start", {**definition(), "modelInput": {}})) is not None


def test_a_request_without_a_sigv4_header_is_refused() -> None:
    for headers in ((), (("authorization", "Bearer not-sigv4"),)):
        with pytest.raises(RefusedError) as caught:
            CODEC.parse(incoming("start", definition(), headers=headers))
        assert caught.value.kind is ErrorKind.UNAUTHORIZED


def test_the_arn_names_the_region_the_signature_names() -> None:
    signed = (
        (
            "authorization",
            "AWS4-HMAC-SHA256 Credential=testing/20261210/ap-south-2/bedrock/aws4_request, "
            "SignedHeaders=host, Signature=" + "0" * 64,
        ),
    )
    codec, _ = make()
    started = body_of(answer(codec, incoming("start", definition(), headers=signed)))
    assert started == {
        "invocationArn": f"arn:aws:bedrock:ap-south-2:{ACCOUNT}:async-invoke/000000000001"
    }
    found = body_of(
        answer(codec, incoming("retrieve", arn=started["invocationArn"], headers=signed))
    )
    assert found["invocationArn"] == started["invocationArn"]
    assert found["modelArn"].startswith(f"arn:aws:bedrock:ap-south-2:{ACCOUNT}:foundation-model/")


def test_the_model_arn_is_the_model_itself_when_it_is_already_an_arn() -> None:
    codec, _ = make()
    provisioned = "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/one"
    assert lookup(codec, start(codec, modelId=provisioned))["modelArn"] == provisioned
    assert lookup(codec, start(codec))["modelArn"] == MODEL_ARN


def test_a_list_is_read_into_its_filters_and_its_page() -> None:
    described = CODEC.parse(
        incoming(
            "list",
            maxResults="5",
            nextToken="page-10",
            statusEquals="Completed",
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
        described.ascending,
        described.after,
        described.before,
    ) == (5, "page-10", "Completed", True, NOW, NOW + 1)
    plain = CODEC.parse(incoming("list", maxResults="5000"))
    assert isinstance(plain, ListRequest)
    assert (plain.limit, plain.token, plain.ascending, plain.after, plain.before) == (
        DEFAULT_LIMIT,
        "",
        False,
        None,
        None,
    )


def test_a_page_token_the_mock_never_gave_is_refused() -> None:
    with pytest.raises(RefusedError, match="nextToken 'nope' is not one this mock gave"):
        CODEC.parse(incoming("list", nextToken="nope"))
    with pytest.raises(RefusedError, match="submitTimeBefore must be an ISO 8601 time"):
        CODEC.parse(incoming("list", submitTimeBefore="soon"))


# --- one invocation: the states a client sees, in order ---


def test_an_invocation_completes_on_the_first_request_that_asks_for_it() -> None:
    codec, _ = make()
    started = start(codec, clientRequestToken="token-1")
    assert started == {"invocationArn": f"{PREFIX}000000000001"}
    response = answer(codec, incoming("retrieve", arn=started["invocationArn"]))
    assert body_of(response) == {
        "invocationArn": started["invocationArn"],
        "modelArn": MODEL_ARN,
        "clientRequestToken": "token-1",
        "status": "Completed",
        "submitTime": SUBMITTED,
        "lastModifiedTime": SUBMITTED,
        "endTime": SUBMITTED,
        "outputDataConfig": OUTPUT,
    }
    headers = dict(response.headers)
    assert headers["content-type"] == "application/json"
    assert uuid.UUID(headers["x-amzn-requestid"])
    assert "x-amzn-bedrock-invocation-latency" not in headers


def test_pending_keeps_an_invocation_in_progress_for_the_polls_asked() -> None:
    codec, _ = make()
    # The directive on the request that starts the invocation sets its course.
    invocation = start(codec, {"job": "pending", "polls": 2})
    assert statuses(codec, invocation, 4) == ["InProgress", "InProgress", "Completed", "Completed"]
    # So does a directive on a lookup.
    codec, _ = make()
    invocation = start(codec)
    running = lookup(codec, invocation, {"job": "pending", "polls": 2})
    assert (running["status"], "endTime" in running, "failureMessage" in running) == (
        "InProgress",
        False,
        False,
    )
    assert statuses(codec, invocation, 3) == ["InProgress", "Completed", "Completed"]


def test_pending_keeps_an_invocation_in_progress_until_its_time_has_come() -> None:
    codec, clock = make()
    invocation = start(codec, {"job": "pending", "pending_ms": 5000})
    assert statuses(codec, invocation, 3) == ["InProgress"] * 3
    clock.now += 5
    assert statuses(codec, invocation, 2) == ["Completed"] * 2


def test_an_invocation_heading_to_fail_fails_once_its_polls_are_spent() -> None:
    codec, _ = make()
    invocation = start(codec, {"job": "fail", "polls": 1})
    assert statuses(codec, invocation, 3) == ["InProgress", "Failed", "Failed"]


def test_a_marker_in_the_model_input_sets_the_course() -> None:
    codec, _ = make()
    text = 'A cat walking [[stuntllm:{"job": "pending", "polls": 2}]]'
    request = incoming("start", definition(modelInput={"textToVideoParams": {"text": text}}))
    invocation = body_of(codec.encode(plan_of(codec, request)))
    assert statuses(codec, invocation, 4) == ["InProgress", "InProgress", "Completed", "Completed"]
    # A marker in the body wins over a directive in a header.
    codec, _ = make()
    request = incoming("start", definition(modelInput={"text": "a cat [[stuntllm:job=fail]]"}))
    invocation = body_of(codec.encode(plan_of(codec, request, marker="job=complete")))
    assert lookup(codec, invocation)["status"] == "Failed"


def test_a_directive_on_a_lookup_sets_the_course_again() -> None:
    codec, _ = make()
    invocation = start(codec, {"job": "pending", "polls": 50})
    assert statuses(codec, invocation, 2) == ["InProgress"] * 2
    assert lookup(codec, invocation, {"job": "complete"})["status"] == "Completed"
    # Asking again for the course an invocation already has does not restart its polls.
    codec, _ = make()
    invocation = start(codec, {"job": "pending", "polls": 2})
    assert [
        lookup(codec, invocation, {"job": "pending", "polls": 2})["status"] for _ in range(3)
    ] == ["InProgress", "InProgress", "Completed"]


def test_a_failed_invocation_says_what_the_test_told_it_to() -> None:
    codec, _ = make()
    invocation = start(codec, {"job": "fail", "job_error": "The model could not be reached."})
    failed = lookup(codec, invocation)
    assert (failed["status"], failed["failureMessage"], failed["endTime"]) == (
        "Failed",
        "The model could not be reached.",
        SUBMITTED,
    )
    assert lookup(codec, start(codec, {"job": "fail"}))["failureMessage"] == FAILED_MESSAGE


def test_an_invocation_that_times_out_says_it_failed() -> None:
    """This service has no status for an expired invocation: it says it failed, and why."""
    codec, _ = make()
    invocation = start(codec, {"job": "expire"})
    expired = lookup(codec, invocation)
    assert (expired["status"], expired["failureMessage"]) == ("Failed", TIMED_OUT_MESSAGE)
    assert expired["endTime"] == SUBMITTED


def test_an_invocation_the_mock_never_started_is_refused() -> None:
    for identifier in (
        f"{PREFIX}000000000000",
        "000000000000",
        "arn:aws:bedrock:us-east-1:000000000000:model-invocation-job/000000000000",
        "",
    ):
        missing = answer(CODEC, incoming("retrieve", arn=identifier))
        assert missing.status == 400, identifier
        assert dict(missing.headers)["x-amzn-errortype"] == "ValidationException"
        assert body_of(missing)["message"] == (
            f"The specified asynchronous invocation '{identifier}' does not exist."
        )


def test_the_same_client_request_token_makes_one_invocation() -> None:
    codec, _ = make()
    first = start(codec, clientRequestToken="token-1")
    again = start(codec, clientRequestToken="token-1", modelInput={"text": "a dog"})
    other = start(codec, clientRequestToken="token-2")
    assert again == first
    assert other["invocationArn"] != first["invocationArn"]
    assert len(codec.jobs) == 2
    # It is the first invocation, with the input it was first given.
    kept = codec.jobs.get(first["invocationArn"].rsplit("/", 1)[-1])
    assert kept is not None
    assert kept.payload["modelInput"] == INPUT
    assert isinstance(CODEC.parse(incoming("retrieve", arn=first["invocationArn"])), LookupRequest)


# --- the list ---


def test_the_list_is_newest_first_and_pages_by_token() -> None:
    codec, _ = make()
    made = [start(codec)["invocationArn"] for _ in range(3)]
    page = body_of(answer(codec, incoming("list")))
    assert [item["invocationArn"] for item in page["asyncInvokeSummaries"]] == made[::-1]
    assert "nextToken" not in page
    page = body_of(answer(codec, incoming("list", maxResults="2")))
    assert [item["invocationArn"] for item in page["asyncInvokeSummaries"]] == made[:0:-1]
    assert page["nextToken"] == "page-2"
    rest = body_of(answer(codec, incoming("list", maxResults="2", nextToken="page-2")))
    assert [item["invocationArn"] for item in rest["asyncInvokeSummaries"]] == made[:1]
    assert "nextToken" not in rest
    assert arns(codec, sortOrder="Ascending") == made


def test_the_list_filters_by_status_and_submission_time() -> None:
    codec, clock = make()
    first = start(codec)
    clock.now += 10
    running = start(codec, {"job": "pending", "polls": 50})
    failed = start(codec, {"job": "fail"})
    plain = start(codec)
    newest_first = [plain, failed, running, first]
    assert arns(codec) == [item["invocationArn"] for item in newest_first]
    assert arns(codec, statusEquals="Completed") == [plain["invocationArn"], first["invocationArn"]]
    assert arns(codec, statusEquals="InProgress") == [running["invocationArn"]]
    assert arns(codec, statusEquals="Failed") == [failed["invocationArn"]]
    assert arns(codec, submitTimeAfter=SUBMITTED) == [
        item["invocationArn"] for item in newest_first
    ]
    assert arns(codec, submitTimeAfter=A_SECOND_LATER) == [
        item["invocationArn"] for item in newest_first[:3]
    ]
    assert arns(codec, submitTimeBefore=SUBMITTED) == [first["invocationArn"]]


def test_the_list_looks_at_every_invocation_so_that_a_directive_or_time_moves_them() -> None:
    codec, _ = make()
    start(codec)
    start(codec, {"job": "pending", "polls": 50})
    start(codec, {"job": "fail"})
    assert [item["status"] for item in summaries(codec)] == ["Failed", "InProgress", "Completed"]


def test_reset_forgets_every_invocation_and_every_token() -> None:
    codec, _ = make()
    first = start(codec, clientRequestToken="token-1")
    assert len(codec.jobs) == 1
    codec.reset()
    assert (len(codec.jobs), arns(codec)) == (0, [])
    # The token makes a new invocation instead of finding the old one.
    again = start(codec, clientRequestToken="token-1")
    assert again["invocationArn"] != first["invocationArn"]
    assert arns(codec) == [again["invocationArn"]]


# --- errors ---


def test_errors_are_in_bedrocks_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "7")
    assert dict(limited.headers)["x-amzn-errortype"] == "ThrottlingException"
    assert CODEC.error(ErrorKind.OVERLOADED).status == 503
