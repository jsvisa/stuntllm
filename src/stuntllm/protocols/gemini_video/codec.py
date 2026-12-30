"""Gemini and Vertex video generation: `predictLongRunning`, and the operation it starts.

A video is made by a long-running operation. A client starts one with `predictLongRunning`, asks
for the operation until it is done, and reads the video from the operation. Three address forms
reach the mock's operations: Vertex AI's
`projects/{project}/locations/{location}/publishers/google/models/{model}`, the same with no
project or location, `publishers/google/models/{model}`, and the Gemini API's `models/{model}`.
The two of Vertex AI take the same answers. The operation's name is what the answer to the start
request says, and what a later request names it by.

The answer to the request that starts an operation says it is not done. Each request that asks
for it then moves it like a job: `fetchPredictOperation`, a GET of its name, and in the Gemini
API form a download of its video. With no directive the operation is done on the first request
that asks; a directive on the start request (a marker in the prompt, the URL or a header) or on
any later request sets its course, and `job_error` is what a failed operation says.

A done operation holds one small fixed sample video, whatever the prompt said. Vertex AI's form
carries it inline as `bytesBase64Encoded` and names a `gcsUri` that has nothing behind it. The
Gemini API's form carries it inline as `encodedVideo` and names a download the mock serves as its
`uri`. A request that names `durationSeconds` is metered in those seconds, on the request whose
answer first finds the operation done. A request that names none is not metered: the mock does
not guess a default.

What an answer carries beyond what the SDK of google-genai reads is a placeholder, as the
samples say.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from typing import Any, ClassVar

from pydantic import BaseModel

from stuntllm.core import models
from stuntllm.core.directives import Directive, strings_of, without_markers
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import Job, JobBoard, JobState
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.transports import samples

KIND = "video"
"""What sort of job a video operation is on the board."""

VIDEO = samples.video()
"""The one sample video a done operation answers with."""

VERTEX_MODEL = "publishers/google/models/{model}"
"""A publisher's model, as Vertex AI's path names it after the project and the location, and as
it names it when the path has neither."""

PLACED = "/v1beta1/projects/{project}/locations/{location}/" + VERTEX_MODEL
"""A model of Vertex AI in a project and a location: the global endpoint's path."""

BARE = "/v1beta1/" + VERTEX_MODEL
"""The same with no project or location in the path: what the SDK of google-genai sends for
Vertex AI with an API key and neither of them."""

API_TYPES: dict[str, tuple[str, str]] = {
    "vertex": (
        "type.googleapis.com/google.cloud.aiplatform.v1.PredictLongRunningMetadata",
        "type.googleapis.com/google.cloud.aiplatform.v1.PredictLongRunningResponse",
    ),
    "gemini": (
        "type.googleapis.com/google.ai.generativelanguage.v1alpha.PredictLongRunningMetadata",
        "type.googleapis.com/google.ai.generativelanguage.v1alpha.PredictLongRunningResponse",
    ),
}
"""The `@type` of a not-done operation's `metadata` and of a done one's `response`, per form."""

RPC: dict[ErrorKind, tuple[int, str]] = {
    ErrorKind.INVALID_REQUEST: (400, "INVALID_ARGUMENT"),
    ErrorKind.UNAUTHORIZED: (401, "UNAUTHENTICATED"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "INVALID_ARGUMENT"),
    ErrorKind.RATE_LIMIT: (429, "RESOURCE_EXHAUSTED"),
    ErrorKind.SERVER_ERROR: (500, "INTERNAL"),
    ErrorKind.OVERLOADED: (503, "UNAVAILABLE"),
}
"""The HTTP status and the `google.rpc.Status` name of each error kind."""

RPC_MESSAGES: dict[ErrorKind, str] = {
    ErrorKind.INVALID_REQUEST: "The request is malformed.",
    ErrorKind.UNAUTHORIZED: "API key not valid. Please pass a valid API key.",
    ErrorKind.CONTEXT_TOO_LONG: (
        "The input token count exceeds the maximum number of tokens allowed for this model."
    ),
    ErrorKind.RATE_LIMIT: "Resource has been exhausted (e.g. check quota).",
    ErrorKind.SERVER_ERROR: "Internal error encountered.",
    ErrorKind.OVERLOADED: "The model is overloaded. Please try again later.",
}
"""What each error says when the server gives no more precise text."""

FAILURE = (3, "INVALID_ARGUMENT", "The video could not be generated.")
"""The `code`, the `status` and the default text of a failed operation's `error`."""

SUCCEEDED, FAILED, PROCESSING = "SUCCEEDED", "FAILED", "PROCESSING"
"""The `metadata.state` of a Gemini API operation: how it ended, or that it has not."""


UNFILTERED: dict[str, Any] = {"raiMediaFilteredCount": 0, "raiMediaFilteredReasons": []}
"""What both forms say of the safety filters, which took nothing: a count and its reasons."""


class Started(BaseModel):
    """What a start request asked for, as the operation repeats it."""

    model_config = models.STRICT

    model: str
    """The resource that started it, without the API's prefix. With the job's id it names
    the operation."""
    prompt: str
    seconds: int | None
    """The `durationSeconds` the request named, or None when it named none."""
    form: str
    """`vertex` or `gemini`: which address form started it, which its answers take."""


class OperationRequest(RequestDescription):
    """A request about video operations, with what its answer needs."""

    name: str = ""
    """The operation's full name, for a request that names one."""
    file: str = ""
    """The file a download asks for: an operation's id."""
    started: Started | None = None


def operation_id() -> str:
    """An operation's id: nineteen digits, as Vertex AI numbers its operations."""
    return f"{int(token_hex()[:15], 16):019d}"


def name_of(job: Job) -> str:
    """An operation's full name: the resource that started it, and the job's id."""
    started: Started = job.payload
    return f"{started.model}/operations/{job.id}"


def rfc3339(seconds: int) -> str:
    """A time in RFC 3339, to the second, as Google's APIs write it."""
    return datetime.fromtimestamp(seconds, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def status_body(status: int, name: str, message: str) -> dict[str, Any]:
    """A `google.rpc.Status`: a failed operation's `error`, or an HTTP error's `error`."""
    return {"code": status, "message": message, "status": name}


def not_found_body(identifier: str) -> dict[str, Any]:
    return {"error": status_body(404, "NOT_FOUND", f"Operation '{identifier}' was not found.")}


def operation_object(job: Job) -> dict[str, Any]:
    """An operation as its form describes it: not done, done with a video, or failed."""
    started: Started = job.payload
    metadata_type, response_type = API_TYPES[started.form]
    object_: dict[str, Any] = {"name": name_of(job), "done": job.ended}
    if started.form == "gemini":
        done = job.state is JobState.COMPLETED
        object_["metadata"] = {
            "@type": metadata_type,
            "state": SUCCEEDED if done else (FAILED if job.ended else PROCESSING),
            "progressPercent": 100 if done else min(90, 20 * job.looks),
        }
    else:
        object_["metadata"] = {
            "@type": metadata_type,
            "model": started.model,
            "genericMetadata": {
                "createTime": rfc3339(job.created_at),
                "updateTime": rfc3339(max(job.entered.values())),
            },
        }
    if job.state is JobState.COMPLETED:
        object_["response"] = _response(started.form, response_type, job.id)
    elif job.ended:
        object_["error"] = status_body(*FAILURE[:2], job.error or FAILURE[2])
    return object_


def _response(form: str, response_type: str, identifier: str) -> dict[str, Any]:
    """A done operation's `response`: the one sample video, inline, as its form carries it."""
    encoded = base64.b64encode(VIDEO.data).decode()
    if form == "gemini":
        return {
            "@type": response_type,
            "generateVideoResponse": {
                "generatedSamples": [
                    {
                        "video": {
                            "uri": f"/v1beta/files/{identifier}:download?alt=media",
                            "encodedVideo": encoded,
                            "encoding": VIDEO.content_type,
                        }
                    }
                ],
                **UNFILTERED,
            },
        }
    return {
        "@type": response_type,
        "videos": [
            {
                "gcsUri": f"gs://stuntllm/{identifier}.mp4",
                "bytesBase64Encoded": encoded,
                "mimeType": VIDEO.content_type,
            }
        ],
        **UNFILTERED,
    }


class GeminiVideoCodec(Codec):
    """Video generation on the Gemini API and Vertex AI: an operation in, an operation out."""

    name: ClassVar[str] = "gemini_video"

    def __init__(self, jobs: JobBoard | None = None) -> None:
        """`jobs` is where the operations are kept as jobs."""
        self.jobs = jobs if jobs is not None else JobBoard(token=operation_id)

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", PLACED + ":predictLongRunning", "start"),
            Route("POST", PLACED + ":fetchPredictOperation", "fetch"),
            Route("POST", BARE + ":predictLongRunning", "start"),
            Route("POST", BARE + ":fetchPredictOperation", "fetch"),
            Route("GET", "/v1beta1/{resource...}/operations/{operation}", "poll"),
            Route("POST", "/v1beta/models/{model}:predictLongRunning", "start"),
            Route("GET", "/v1beta/models/{model}/operations/{operation}", "poll"),
            Route("GET", "/v1beta/files/{file}:download", "download"),
        )

    def names_model(self, request: IncomingRequest) -> bool:
        return request.operation in ("start", "fetch")

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "start":
            return self._read_start(request)
        if request.operation == "fetch":
            name = (request.json or {}).get("operationName")
            if not isinstance(name, str) or not name:
                raise RefusedError(
                    ErrorKind.INVALID_REQUEST, "the body must name the operation: operationName"
                )
            described = OperationRequest(
                protocol=self.name,
                operation="fetch",
                # For a provider to look up. The bare mock's log names no model for a lookup.
                model=request.params["model"] if self.standing_in else "",
                carries_tokens=False,
                name=name,
            )
        elif request.operation == "download":
            described = OperationRequest(
                protocol=self.name,
                operation="download",
                carries_tokens=False,
                file=request.params["file"],
            )
        else:
            # Vertex names the operation by the resource that started it, which the path
            # gives whole; the Gemini API by the model.
            resource = request.params.get("resource") or "models/" + request.params["model"]
            described = OperationRequest(
                protocol=self.name,
                operation="poll",
                carries_tokens=False,
                name=f"{resource}/operations/{request.params['operation']}",
            )
        return described

    def settle(self, request: RequestDescription, directive: Directive) -> RequestDescription:
        """The operation a request asks for moves with the directive in hand, and the request
        carries the seconds of one that completes on it."""
        if not isinstance(request, OperationRequest) or request.started is not None:
            return request
        job = self._job_of(request)
        if job is None or job.ended:
            return request
        self.jobs.look(job, directive)
        started: Started = job.payload
        if job.state is JobState.COMPLETED and started.seconds is not None:
            return request.model_copy(update={"seconds": started.seconds})
        return request

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, OperationRequest):
            raise TypeError("a video operation answer needs a video operation request")
        if request.started is not None:
            job = self.jobs.create(KIND, payload=request.started, directive=plan.directive)
            return json_response(operation_object(job))
        found = self._job_of(request)
        if found is None:
            return json_response(not_found_body(request.file or request.name), status=404)
        if request.operation == "download":
            return self._download(found)
        return json_response(operation_object(found))

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        sent = status if status is not None else RPC[kind][0]
        headers: tuple[tuple[str, str], ...] = ()
        if kind is ErrorKind.RATE_LIMIT:
            headers = (("retry-after", str(retry_after if retry_after is not None else 1)),)
        return json_response(
            {"error": status_body(sent, RPC[kind][1], message or RPC_MESSAGES[kind])}, headers, sent
        )

    def not_found(self, message: str) -> Response:
        return json_response({"error": status_body(404, "NOT_FOUND", message)}, status=404)

    def reset(self) -> None:
        self.jobs.reset()

    def _job_of(self, request: OperationRequest) -> Job | None:
        """The operation a request names, or None when the mock never started one of that name.
        It is looked up by the id its name ends with, and the name must be the whole of it."""
        if request.operation == "download":
            found = self.jobs.get(request.file)
        else:
            found = self.jobs.get(request.name.rpartition("/")[2])
            if found is not None and name_of(found) != request.name:
                return None
        return found if found is not None and found.kind == KIND else None

    def _download(self, job: Job) -> Response:
        """The sample video of a done operation; an operation that is not done has none."""
        if job.state is not JobState.COMPLETED:
            return json_response(
                {
                    "error": status_body(
                        404,
                        "NOT_FOUND",
                        f"Operation '{job.id}' has no video yet: it is not done.",
                    )
                },
                status=404,
            )
        return Response(
            status=200,
            headers=(("content-type", VIDEO.content_type),),
            body=VIDEO.data,
        )

    def _read_start(self, request: IncomingRequest) -> RequestDescription:
        """Read the request that starts an operation: its prompt, and what else it names."""
        body = request.json
        if body is None:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "the body must be a JSON object with `instances`"
            )
        instances = body.get("instances")
        first = instances[0] if isinstance(instances, list) and instances else None
        prompt = first.get("prompt") if isinstance(first, dict) else None
        if not isinstance(prompt, str) or not prompt:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "`instances[0].prompt` is required and must be text"
            )
        parameters = body.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise RefusedError(ErrorKind.INVALID_REQUEST, "`parameters` must be an object")
        seconds = parameters.get("durationSeconds") if parameters else None
        if seconds is not None and (
            not isinstance(seconds, int) or isinstance(seconds, bool) or seconds <= 0
        ):
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "`durationSeconds` must be a whole number of seconds"
            )
        if "project" in request.params:
            form = "vertex"
            place = f"projects/{request.params['project']}/locations/{request.params['location']}"
            resource = f"{place}/{VERTEX_MODEL.format(model=request.params['model'])}"
        elif request.path.startswith(BARE):
            # `path` is the route's own pattern, and it tells Vertex AI's path with no project
            # from the Gemini API's, which names the model alone as it does.
            form = "vertex"
            resource = VERTEX_MODEL.format(model=request.params["model"])
        else:
            form = "gemini"
            resource = f"models/{request.params['model']}"
        return OperationRequest(
            protocol=self.name,
            operation="start",
            model=request.params["model"],
            carries_tokens=False,
            started=Started(
                model=resource,
                prompt=without_markers(prompt),
                seconds=seconds,
                form=form,
            ),
            body_markers=tuple(strings_of(body)),
        )
