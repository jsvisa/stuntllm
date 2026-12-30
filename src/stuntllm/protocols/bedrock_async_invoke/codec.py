"""Amazon Bedrock asynchronous invocation: start, get and list on `bedrock-runtime`.

An asynchronous invocation runs a model whose answer takes a while to make and writes the
result to S3. The mock has no S3 and makes nothing: it keeps the invocation and says how it is
going and how it ended. There is no output to fetch.

An invocation is a job in the sense of `core.jobs`. With no directive it completes on the first
request that asks for it. A directive on the request that starts it says how it ends, as a
marker in its `modelInput` or else in the URL or a header; a directive on a lookup sets its
course again. There is no expiry and no stop here, so an invocation only completes or fails.

The service's model lists no not-found error for a lookup, so the mock answers an invocation it
never started with a `ValidationException`.
"""

from __future__ import annotations

from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import Job, JobBoard, JobState
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.bedrock_runtime import http, invocations
from stuntllm.protocols.bedrock_runtime.invocations import ListRequest, LookupRequest

SERVICE = "bedrock"
KIND = "async-invoke"
"""What an invocation's ARN names: `arn:aws:bedrock:<region>:<account>:async-invoke/<id>`."""

STATUSES: dict[JobState, str] = {
    JobState.IN_PROGRESS: "InProgress",
    JobState.CANCELLING: "InProgress",
    JobState.COMPLETED: "Completed",
    JobState.FAILED: "Failed",
    JobState.EXPIRED: "Failed",
    JobState.CANCELLED: "Failed",
}
"""The `status` of an invocation in each state of its job. This service has no state for
stopping, nor one for expiring: an invocation that did time out says it failed."""

FAILED_MESSAGE = "The asynchronous invocation failed."
"""What a failed invocation says when the test gave it no text."""

TIMED_OUT_MESSAGE = "The asynchronous invocation timed out."
"""What an invocation that expired says when the test gave it no text."""

MISSING = (
    "1 validation error detected: Value null at '{}' failed to satisfy constraint: "
    "Member must not be null"
)
"""What a start request lacks, in the words the service's validator uses."""


class StartRequest(RequestDescription):
    """The request that starts an invocation."""

    region: str = invocations.DEFAULT_REGION
    """The region the request's signature names, which the invocation's ARN names too."""
    invocation: dict[str, Any] | None = None
    """The request as it was sent, without its tags."""


def arn_of(invocation_id: str, region: str) -> str:
    return invocations.arn(SERVICE, f"{KIND}/{invocation_id}", region)


def short_id() -> str:
    """An invocation's id: twelve lowercase hex characters, as the ARN's pattern asks."""
    return token_hex()[:12]


def invocation_object(job: Job, region: str) -> dict[str, Any]:
    """An invocation as the service describes it, in a lookup and in a list's summary alike.

    A member the invocation has nothing to say for is left out.
    """
    source: dict[str, Any] = job.payload
    fields: dict[str, Any] = {
        "invocationArn": arn_of(job.id, region),
        "modelArn": invocations.model_arn(source["modelId"], region),
        "clientRequestToken": source.get(invocations.TOKEN),
        "status": STATUSES[job.state],
        "failureMessage": _failure(job),
        **invocations.times(job),
        "outputDataConfig": source["outputDataConfig"],
    }
    return {key: value for key, value in fields.items() if value is not None}


def _failure(job: Job) -> str | None:
    """What an invocation that did not complete says: nothing while there is still hope."""
    if job.state is JobState.FAILED:
        return job.error or FAILED_MESSAGE
    if job.state is JobState.EXPIRED:
        return job.error or TIMED_OUT_MESSAGE
    if job.state is JobState.CANCELLED:
        return job.error or FAILED_MESSAGE
    return None


class BedrockAsyncInvokeCodec(Codec):
    """The `bedrock-runtime` service's asynchronous invocation: rest-json in and out."""

    name: ClassVar[str] = "bedrock_async_invoke"

    def __init__(self, jobs: JobBoard | None = None) -> None:
        """`jobs` is where the invocations are kept as jobs."""
        self.jobs = jobs if jobs is not None else JobBoard(token=short_id)
        self._tokens = invocations.Tokens()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/async-invoke", "start"),
            Route("GET", "/async-invoke", "list"),
            Route("GET", "/async-invoke/{invocationArn...}", "retrieve"),
        )

    def names_model(self, request: IncomingRequest) -> bool:
        return request.operation == "start"

    def parse(self, request: IncomingRequest) -> RequestDescription:
        http.require_sigv4(request)
        if request.operation == "start":
            return self._read_start(request)
        if request.operation == "list":
            return invocations.read_list(request, self.name)
        return LookupRequest(
            protocol=self.name,
            operation="retrieve",
            carries_tokens=False,
            identifier=request.params.get("invocationArn", ""),
            region=invocations.region_of(request),
        )

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        headers = http.response_headers(http.request_id_of(plan.id), invoked=False)
        if isinstance(request, ListRequest):
            return json_response(self._page(request), headers)
        if isinstance(request, StartRequest):
            if request.invocation is None:
                raise TypeError("a start answer needs the request that starts the invocation")
            job = invocations.start(
                self.jobs, KIND, request.invocation, plan.directive, self._tokens
            )
            return json_response({"invocationArn": arn_of(job.id, request.region)}, headers)
        if isinstance(request, LookupRequest):
            found = self.jobs.get(invocations.identifier_of(request.identifier))
            if found is None or found.kind != KIND or not request.identifier.startswith("arn:"):
                return http.not_found(
                    "asynchronous invocation",
                    request.identifier,
                    exception="ValidationException",
                    status=400,
                )
            self.jobs.look(found, plan.directive)
            return json_response(invocation_object(found, request.region), headers)
        raise TypeError("an asynchronous invocation answer needs one of its own requests")

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return http.error_response(kind, message, status, retry_after)

    def not_found(self, message: str) -> Response:
        return http.not_found_response(message)

    def reset(self) -> None:
        self.jobs.reset()
        self._tokens.clear()

    def _page(self, request: ListRequest) -> dict[str, Any]:
        """One page of the invocations, the newest first unless ascending order is asked for."""
        jobs = self.jobs.all(KIND)
        for job in jobs:
            self.jobs.look(job)
        if request.status:
            jobs = [job for job in jobs if STATUSES[job.state] == request.status]
        shown, token = invocations.window(jobs, request)
        body: dict[str, Any] = {
            "asyncInvokeSummaries": [invocation_object(job, request.region) for job in shown]
        }
        if token:
            body["nextToken"] = token
        return body

    def _read_start(self, request: IncomingRequest) -> StartRequest:
        """Read the request that starts an invocation. Its `modelInput` is where a marker sits."""
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        model_id = body.get("modelId")
        if not isinstance(model_id, str) or not model_id:
            raise RefusedError(ErrorKind.INVALID_REQUEST, MISSING.format("modelId"))
        if body.get("modelInput") is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, MISSING.format("modelInput"))
        output = body.get("outputDataConfig")
        if not isinstance(output, dict) or not isinstance(output.get("s3OutputDataConfig"), dict):
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "outputDataConfig must name its s3OutputDataConfig"
            )
        return StartRequest(
            protocol=self.name,
            operation="start",
            model=model_id,
            carries_tokens=False,
            body_markers=(body["modelInput"],),
            region=invocations.region_of(request),
            invocation={key: body[key] for key in body if key != "tags"},
        )
