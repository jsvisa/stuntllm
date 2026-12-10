"""Amazon Bedrock model invocation jobs: batch inference on the `bedrock` service.

A model invocation job reads its input from S3 and writes its output there. The mock has no S3,
so it serves the job's control plane only: a job is created, looked up, listed and stopped, and
reports the states and the times a real one would. It reads no input and writes no output. A
job stands for one record, and says so once it has ended: processed and succeeded when it
completed, processed and failed when it failed, untouched when it expired or was stopped. Tags
are not kept.

A job is a job in the sense of `core.jobs`. A directive on a request that names it says how it
ends; with none it completes on the first request that asks for it. The request that creates it
is the job's definition, which has nowhere a marker would fit, so a directive for a new job
comes from the URL or a header.

A create request that repeats a `clientRequestToken` the mock has already made a job from is
answered with that job's ARN, as an idempotency token asks.
"""

from __future__ import annotations

from typing import Any, ClassVar

from stuntllm.core.directives import Directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import Job, JobBoard, JobState
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.bedrock_runtime import http, invocations

SERVICE = "bedrock"
KIND = "model-invocation-job"
"""What a job's ARN names: `arn:aws:bedrock:<region>:<account>:model-invocation-job/<id>`."""

STATUSES: dict[JobState, str] = {
    JobState.IN_PROGRESS: "InProgress",
    JobState.COMPLETED: "Completed",
    JobState.FAILED: "Failed",
    JobState.EXPIRED: "Expired",
    JobState.CANCELLING: "Stopping",
    JobState.CANCELLED: "Stopped",
}
"""The `status` of a job in each state of its job."""

REQUIRED = ("jobName", "roleArn", "modelId", "inputDataConfig", "outputDataConfig")
"""What a create request has to name, as the service model requires them."""

CONFIGS = ("inputDataConfig", "outputDataConfig")
"""The two members of a create request that are objects in their own right."""

RECORDS = 1
"""The records a job stands for: the mock has no input to count."""

DEFAULT_LIMIT = 100
"""How many jobs a page of the list holds unless fewer are asked for."""

MAX_RESULTS = 1000
"""The most jobs a page holds, as the service model says."""

FAILED_MESSAGE = "The model invocation job failed."
"""What a failed job says when the test gave it no text."""

MISSING = (
    "1 validation error detected: Value null at '{}' failed to satisfy constraint: "
    "Member must not be null"
)
"""What a create request lacks, in the words the service's validator uses."""


class JobRequest(RequestDescription):
    """A request to the model invocation jobs API, with what its answer needs."""

    arn: str = ""
    """The `jobIdentifier` of a lookup or a stop: the id alone, or the whole ARN."""
    region: str = invocations.DEFAULT_REGION
    """The region the request's signature names, which the job's ARN names too."""
    job: dict[str, Any] | None = None
    """The request that creates a job, as it was sent."""
    status: str = ""
    name: str = ""
    """The list's filters: the status a job must have, the text its name must hold."""
    token: str = ""
    limit: int = DEFAULT_LIMIT
    ascending: bool = False
    after: int | None = None
    before: int | None = None
    """The list's bounds: when a job must have been submitted, at or after and at or before."""


def arn_of(job_id: str, region: str) -> str:
    return invocations.arn(SERVICE, f"{KIND}/{job_id}", region)


def id_of(identifier: str) -> str:
    """The id in a `jobIdentifier`, which is the id alone or the whole ARN."""
    return identifier.rsplit("/", 1)[-1]


def short_id() -> str:
    """A job's id: twelve lowercase hex characters, as the ARN's pattern asks."""
    return token_hex()[:12]


def job_object(job: Job, region: str) -> dict[str, Any]:
    """A job as the service describes it, in a lookup and in a list's summary alike.

    A member the job has nothing to say for is left out.
    """
    source: dict[str, Any] = job.payload
    ended = job.state if job.ended else None
    fields: dict[str, Any] = {
        "jobArn": arn_of(job.id, region),
        "jobName": source["jobName"],
        "clientRequestToken": source.get("clientRequestToken"),
        "modelId": source["modelId"],
        "roleArn": source["roleArn"],
        "status": STATUSES[job.state],
        "message": (job.error or FAILED_MESSAGE) if job.state is JobState.FAILED else None,
        "submitTime": invocations.iso8601(job.created_at),
        "lastModifiedTime": invocations.iso8601(max(job.entered.values(), default=job.created_at)),
        "endTime": invocations.iso8601(job.since(ended)) if ended is not None else None,
        "inputDataConfig": source["inputDataConfig"],
        "outputDataConfig": source["outputDataConfig"],
        "vpcConfig": source.get("vpcConfig"),
        "timeoutDurationInHours": source.get("timeoutDurationInHours"),
        "jobExpirationTime": invocations.iso8601(job.expires_at)
        if "timeoutDurationInHours" in source
        else None,
        "modelInvocationType": source.get("modelInvocationType"),
        **_counts(job),
    }
    return {key: value for key, value in fields.items() if value is not None}


def _counts(job: Job) -> dict[str, int]:
    """A job's record counts: nothing until it has ended, then its one record, by how it ended."""
    total = RECORDS if job.ended else 0
    failed = RECORDS if job.state is JobState.FAILED else 0
    ran = total if job.state in (JobState.COMPLETED, JobState.FAILED) else 0
    return {
        "totalRecordCount": total,
        "processedRecordCount": ran,
        "successRecordCount": ran - failed,
        "errorRecordCount": failed,
    }


class BedrockBatchCodec(Codec):
    """The `bedrock` service's model invocation jobs: rest-json in and out."""

    name: ClassVar[str] = "bedrock_batch"

    def __init__(self, jobs: JobBoard | None = None) -> None:
        """`jobs` is where the model invocation jobs are kept as jobs."""
        self.jobs = jobs if jobs is not None else JobBoard(token=short_id)
        self._by_token: dict[str, str] = {}
        """The job each `clientRequestToken` made, by token."""

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/model-invocation-job", "create"),
            Route("GET", "/model-invocation-jobs", "list"),
            Route("GET", "/model-invocation-job/{jobIdentifier...}", "retrieve"),
            Route("POST", "/model-invocation-job/{jobIdentifier...}/stop", "stop"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        http.require_sigv4(request)
        region = invocations.region_of(request)
        if request.operation == "create":
            return self._read_create(request, region)
        if request.operation == "list":
            return self._read_list(request, region)
        return JobRequest(
            protocol=self.name,
            operation=request.operation,
            carries_tokens=False,
            arn=request.params.get("jobIdentifier", ""),
            region=region,
        )

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, JobRequest):
            raise TypeError("a model invocation job answer needs a job request")
        headers = http.response_headers(http.request_id_of(plan.id))
        if request.job is not None:
            job = self._create(request.job, plan.directive)
            return json_response({"jobArn": arn_of(job.id, request.region)}, headers)
        if request.operation == "list":
            return json_response(self._page(request), headers)
        found = self.jobs.get(id_of(request.arn))
        if found is None or found.kind != KIND:
            return http.not_found("model invocation job", request.arn)
        if request.operation == "stop":
            if found.ended:
                return http.error_response(
                    ErrorKind.INVALID_REQUEST,
                    f"Job {request.arn} is in status {STATUSES[found.state]} and can no longer "
                    "be stopped.",
                )
            # The answer to a stop is empty; the next look finds the job stopped.
            self.jobs.cancel(found)
            return json_response({}, headers)
        self.jobs.look(found, plan.directive)
        return json_response(job_object(found, request.region), headers)

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return http.error_response(kind, message, status, retry_after)

    def reset(self) -> None:
        self.jobs.reset()
        self._by_token.clear()

    def _create(self, body: dict[str, Any], directive: Directive) -> Job:
        """The job a create request makes, or the one its idempotency token already made."""
        token = body.get("clientRequestToken")
        if token:
            made = self._by_token.get(str(token))
            job = self.jobs.get(made) if made is not None else None
            if job is not None and job.kind == KIND:
                return job
        job = self.jobs.create(KIND, payload=body, directive=directive)
        job.expires_at = _expires(job.created_at, body)
        if token:
            self._by_token[str(token)] = job.id
        return job

    def _page(self, request: JobRequest) -> dict[str, Any]:
        """One page of the jobs, the newest first unless ascending order is asked for."""
        page = self.jobs.all(KIND)
        for job in page:
            self.jobs.look(job)
        if not request.ascending:
            page.reverse()
        if request.status:
            page = [job for job in page if STATUSES[job.state] == request.status]
        if request.name:
            page = [job for job in page if request.name in str(job.payload["jobName"])]
        if request.after is not None:
            page = [job for job in page if job.created_at >= request.after]
        if request.before is not None:
            page = [job for job in page if job.created_at <= request.before]
        shown, token = invocations.page(page, request.token, request.limit)
        body: dict[str, Any] = {
            "invocationJobSummaries": [job_object(job, request.region) for job in shown]
        }
        if token:
            body["nextToken"] = token
        return body

    def _read_create(self, request: IncomingRequest, region: str) -> JobRequest:
        """Read the request that creates a job: what it names, and what it says of itself."""
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        for key in REQUIRED:
            if not body.get(key):
                raise RefusedError(ErrorKind.INVALID_REQUEST, MISSING.format(key))
        for key in CONFIGS:
            if not isinstance(body[key], dict):
                raise RefusedError(ErrorKind.INVALID_REQUEST, f"{key} must be an object")
        return JobRequest(
            protocol=self.name,
            operation="create",
            model=body["modelId"] if isinstance(body["modelId"], str) else "",
            carries_tokens=False,
            region=region,
            job={key: body[key] for key in body if key != "tags"},
        )

    def _read_list(self, request: IncomingRequest, region: str) -> JobRequest:
        """Read a list request: its filters, its page and its order.

        The names of the query are matched without regard to case, as the service model says of
        every member.
        """
        query = {key.lower(): value for key, value in request.query}
        limit = query.get("maxresults", "")
        token = query.get("nexttoken", "")
        if token and invocations.offset_of(token) is None:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, f"nextToken '{token}' is not one this mock gave."
            )
        return JobRequest(
            protocol=self.name,
            operation="list",
            carries_tokens=False,
            region=region,
            status=query.get("statusequals", ""),
            name=query.get("namecontains", ""),
            token=token,
            limit=int(limit)
            if limit.isdigit() and 0 < int(limit) <= MAX_RESULTS
            else DEFAULT_LIMIT,
            ascending=query.get("sortorder", "Descending") == "Ascending",
            after=_bound(query, "submittimeafter", "submitTimeAfter"),
            before=_bound(query, "submittimebefore", "submitTimeBefore"),
        )


def _bound(query: dict[str, str], key: str, member: str) -> int | None:
    """The moment a list's time bound names, or None when the list names none. `key` is the
    bound's name as the server lower-cased it, `member` its name as the service does."""
    if not query.get(key):
        return None
    seconds = invocations.epoch(query[key])
    if seconds is None:
        raise RefusedError(ErrorKind.INVALID_REQUEST, f"{member} must be an ISO 8601 time")
    return seconds


def _expires(created_at: int, body: dict[str, Any]) -> int | None:
    """When an unfinished job expires: `timeoutDurationInHours` after its creation, or never."""
    hours = body.get("timeoutDurationInHours")
    if isinstance(hours, int) and not isinstance(hours, bool) and hours > 0:
        return created_at + hours * 3600
    return None
