"""OpenAI Batch: `/v1/batches`.

A batch takes its requests from a file uploaded with `purpose=batch`: one JSON object a line,
each a request to Chat Completions, to the Responses API or to Embeddings, with the directive
for its answer in the body's last user turn. When the batch completes, every line is answered
as its own codec would answer it, through the shared `openai_compat` library, and the answers
are written to two more files: the output file for the lines that succeeded and the error file
for the others. The files live in the `FileStore` the Files codec serves: the registry hands
both codecs the same one.

A batch is a job in the sense of `core.jobs`. A directive on the request that creates it, or
on one that asks for it, says how it ends; with none it completes on the first request that
asks for it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from stuntllm.core import jsonio, models
from stuntllm.core.directives import DirectiveError, resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import FileStore, Job, JobBoard, JobState
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan, token_hex
from stuntllm.core.response import Response
from stuntllm.core.usage import Usage
from stuntllm.protocols.base import (
    ERROR_STATUS,
    Codec,
    IncomingRequest,
    RefusedError,
    Route,
    json_response,
    shapes_of,
    under_shape,
)
from stuntllm.protocols.openai_compat import chat, embeddings, errors, request, responses
from stuntllm.protocols.openai_compat.http import response_headers
from stuntllm.specs import openai_chat as chat_spec
from stuntllm.specs import openai_embeddings as embeddings_spec
from stuntllm.specs import openai_responses as responses_spec

DEFAULT_LIMIT = 100
"""How many batches a page of the list holds unless fewer are asked for."""

LIFETIME = 30 * 24 * 60 * 60
"""How long after its creation a batch object says it expires."""

FAILED_MESSAGE = "The batch failed while it was being processed."
"""What a failed batch says when the test gave it no text."""

STATUSES: dict[JobState, str] = {
    JobState.IN_PROGRESS: "in_progress",
    JobState.COMPLETED: "completed",
    JobState.FAILED: "failed",
    JobState.EXPIRED: "expired",
    JobState.CANCELLING: "cancelling",
    JobState.CANCELLED: "cancelled",
}
"""The `status` of a batch in each state of its job."""


class BatchInput(BaseModel):
    """What a batch was created from, with the lines of its input file as they were read."""

    model_config = models.STRICT

    endpoint: str
    completion_window: str
    input_file_id: str
    metadata: dict[str, str]
    lines: tuple[Any, ...]
    """Each line as the JSON it holds, or None when it is not JSON."""
    refused: dict[int, tuple[str, bool] | str] = Field(default_factory=dict)
    """The lines the provider's plain route would refuse for their model, by position: what
    `Codec.line_refusal` says of the model, or the schema's problem with it."""
    shapes: dict[int, dict[str, Any]] = Field(default_factory=dict)
    """The content that fills each line that forces a shape, by position, made with the batch
    (`base.shapes_of`)."""


class BatchRequest(RequestDescription):
    """A request to the Batch API, with what its answer needs."""

    batch_id: str = ""
    after: str = ""
    limit: int = DEFAULT_LIMIT
    batch: BatchInput | None = None


@dataclass(frozen=True)
class Result:
    """What completing a batch produced: its two files, its request counts and its tokens."""

    output_file_id: str | None
    error_file_id: str | None
    completed: int
    failed: int
    usage: dict[str, Any]


@dataclass(frozen=True)
class _Endpoint:
    """One API a batch's lines can call: how a line to it is read, answered and refused."""

    name: str
    operation: str
    describe: Callable[[str, str, Mapping[str, Any]], RequestDescription]
    encode: Callable[[ResponsePlan], Response]
    error_body: Callable[[ErrorKind, str | None], dict[str, Any]]
    table: errors.Table
    validate: Callable[[object], list[str]]
    """The schema the API's own route holds a body to."""


def _chat(plan: ResponsePlan) -> Response:
    return json_response(chat.completion(plan))


def _responses(plan: ResponsePlan) -> Response:
    body = responses.response_object(plan, responses.STATUSES[plan.stop])
    # A batch's answers are not kept for retrieval, and do not say they are.
    return json_response({**body, "store": False})


_CHAT = _Endpoint(
    "openai_chat",
    "chat",
    request.chat_description,
    _chat,
    errors.error_body,
    errors.ERRORS,
    chat_spec.validate,
)
_RESPONSES = _Endpoint(
    "openai_responses",
    "responses",
    request.responses_description,
    _responses,
    errors.responses_error_body,
    errors.RESPONSES_ERRORS,
    responses_spec.validate,
)
_EMBEDDINGS = _Endpoint(
    "openai_embeddings",
    "embeddings",
    request.embeddings_description,
    embeddings.embedding_response,
    errors.error_body,
    errors.ERRORS,
    embeddings_spec.validate,
)

ENDPOINTS: dict[str, _Endpoint] = {
    "/v1/chat/completions": _CHAT,
    "/chat/completions": _CHAT,
    "/v1/responses": _RESPONSES,
    "/responses": _RESPONSES,
    "/v1/embeddings": _EMBEDDINGS,
    "/embeddings": _EMBEDDINGS,
}
"""The APIs whose lines the mock answers, by the `url` a line names."""


ENDED = (JobState.FAILED, JobState.EXPIRED, JobState.CANCELLED)
"""How a batch can end without completing. Its requests then all count as failed."""


def _counts(lines: Sequence[Any], state: JobState, completed: int, failed: int) -> dict[str, int]:
    """A batch's request counts: nothing is done until it completes, and a batch that ends
    another way completed none of its requests."""
    total = len(lines)
    if state in ENDED:
        return {"total": total, "completed": 0, "failed": total}
    return {"total": total, "completed": completed, "failed": failed}


def batch_object(job: Job, *, fresh: bool = False) -> dict[str, Any]:
    """The Batch object of a job.

    `fresh` is the answer to the request that created the batch: a batch is validating when it
    has just been created.
    """
    source: BatchInput = job.payload
    state = job.state
    result = job.result if isinstance(job.result, Result) and state is JobState.COMPLETED else None
    body: dict[str, Any] = {
        "id": f"batch_{job.id}",
        "object": "batch",
        "endpoint": source.endpoint,
        "errors": None,
        "input_file_id": source.input_file_id,
        "completion_window": source.completion_window,
        "status": "validating" if fresh and state is JobState.IN_PROGRESS else STATUSES[state],
        "output_file_id": result.output_file_id if result else None,
        "error_file_id": result.error_file_id if result else None,
        "created_at": job.created_at,
        "in_progress_at": None if fresh else job.since(JobState.IN_PROGRESS),
        "expires_at": job.expires_at,
        "finalizing_at": None,
        "completed_at": job.since(JobState.COMPLETED),
        "failed_at": job.since(JobState.FAILED),
        "expired_at": job.since(JobState.EXPIRED),
        "cancelling_at": job.since(JobState.CANCELLING),
        "cancelled_at": job.since(JobState.CANCELLED),
        "request_counts": _counts(
            source.lines, state, result.completed if result else 0, result.failed if result else 0
        ),
        "metadata": source.metadata,
        "usage": result.usage if result else None,
    }
    if state is JobState.FAILED:
        body["errors"] = {
            "object": "list",
            "data": [
                {
                    "code": "invalid_request",
                    "line": None,
                    "message": job.error or FAILED_MESSAGE,
                    "param": None,
                }
            ],
        }
    return body


class OpenAIBatchCodec(Codec):
    """OpenAI's Batch API: JSON in and out, with JSONL files for its input and its answers."""

    name: ClassVar[str] = "openai_batch"

    def __init__(self, files: FileStore | None = None, jobs: JobBoard | None = None) -> None:
        """`files` is the Files API's store and `jobs` where batches are kept as jobs."""
        self.files = files if files is not None else FileStore()
        self.jobs = jobs if jobs is not None else JobBoard()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/batches", "create"),
            Route("GET", "/v1/batches", "list"),
            Route("GET", "/v1/batches/{batch_id}", "retrieve"),
            Route("POST", "/v1/batches/{batch_id}/cancel", "cancel"),
            Route("POST", "/batches", "create"),
            Route("GET", "/batches", "list"),
            Route("GET", "/batches/{batch_id}", "retrieve"),
            Route("POST", "/batches/{batch_id}/cancel", "cancel"),
        )

    def names_model(self, request: IncomingRequest) -> bool:
        return False

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "create":
            return self._read_create(request)
        if request.operation == "list":
            limit = dict(request.query).get("limit", "")
            return BatchRequest(
                protocol=self.name,
                operation="list",
                carries_tokens=False,
                after=dict(request.query).get("after", ""),
                limit=int(limit) if limit.isdigit() and int(limit) > 0 else DEFAULT_LIMIT,
            )
        return BatchRequest(
            protocol=self.name,
            operation=request.operation,
            carries_tokens=False,
            batch_id=request.params.get("batch_id", ""),
        )

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, BatchRequest):
            raise TypeError("a Batch answer needs a Batch request")
        headers = response_headers(plan.id)
        if request.batch is not None:
            created = self.jobs.create("batch", payload=request.batch, directive=plan.directive)
            created.expires_at = created.created_at + LIFETIME
            return json_response(batch_object(created, fresh=True), headers)
        if request.operation == "list":
            return json_response(self._page(request), headers)
        job = self.jobs.get(request.batch_id.removeprefix("batch_"))
        if job is None or job.kind != "batch":
            return self._missing(plan.id, "batch", request.batch_id)
        if request.operation == "cancel":
            # The answer to a cancel shows the batch cancelling; the next look finds it cancelled.
            self.jobs.cancel(job)
        else:
            self.jobs.look(job, plan.directive)
        return json_response(batch_object(self._finished(job)), headers)

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return errors.error_response(kind, message, status, retry_after, request_id=token_hex())

    def reset(self) -> None:
        self.jobs.reset()

    def _page(self, request: BatchRequest) -> dict[str, Any]:
        """One page of the batches, the newest first, each looked at as time has gone by."""
        page = self.jobs.all("batch")
        for job in page:
            self.jobs.look(job)
        page.reverse()
        if request.after:
            after = next(
                (at for at, job in enumerate(page) if f"batch_{job.id}" == request.after), 0
            )
            page = page[after + 1 :]
        shown, rest = page[: request.limit], page[request.limit :]
        return {
            "object": "list",
            "data": [batch_object(self._finished(job)) for job in shown],
            "has_more": bool(rest),
            "first_id": f"batch_{shown[0].id}" if shown else None,
            "last_id": f"batch_{shown[-1].id}" if shown else None,
        }

    def _refused(self, label: str, lines: Sequence[Any]) -> dict[int, tuple[str, bool] | str]:
        """The lines the plain route of the create's provider would refuse for their model."""
        refused: dict[int, tuple[str, bool] | str] = {}
        for number, line in enumerate(lines):
            if self.line_refusal is None or not isinstance(line, dict):
                continue
            endpoint = ENDPOINTS.get(str(line.get("url", "")))
            if endpoint is None:
                continue
            body = line.get("body")
            body = body if isinstance(body, dict) else {}
            model = body.get("model")
            named = isinstance(model, str) and bool(model)
            why: tuple[str, bool] | str | None = self.line_refusal(
                label, endpoint.name, str(model) if named else ""
            )
            if why is not None or not named:
                # The route holds the body to the schema first, then looks the model up.
                problems = endpoint.validate(body)
                why = problems[0] if problems else why
            if why is not None:
                refused[number] = why
        return refused

    def _finished(self, job: Job) -> Job:
        """A completed batch whose lines have been answered.

        They are answered once, and written to two files that the Files API serves: the output
        file for the lines that succeeded and the error file for the others.
        """
        if job.state is not JobState.COMPLETED or job.result is not None:
            return job
        output: list[dict[str, Any]] = []
        error: list[dict[str, Any]] = []
        counted = Usage(input_tokens=0, output_tokens=0)
        refused = job.payload.refused
        shapes = job.payload.shapes
        for number, line in enumerate(job.payload.lines):
            answered, usage, ok = (
                _refused_line(line, refused[number])
                if number in refused
                else answer_line(line, self.defaults, shapes.get(number))
            )
            (output if ok else error).append(answered)
            if usage is not None:
                counted = Usage(
                    input_tokens=counted.input_tokens + usage.input_tokens,
                    output_tokens=counted.output_tokens + usage.output_tokens,
                    cache_read_tokens=counted.cache_read_tokens + usage.cache_read_tokens,
                    reasoning_tokens=counted.reasoning_tokens + usage.reasoning_tokens,
                )
        job.result = Result(
            output_file_id=self._write(output, job, "output"),
            error_file_id=self._write(error, job, "errors"),
            completed=len(output),
            failed=len(error),
            usage={
                "input_tokens": counted.input_tokens,
                "input_tokens_details": {"cached_tokens": counted.cache_read_tokens},
                "output_tokens": counted.output_tokens,
                "output_tokens_details": {"reasoning_tokens": counted.reasoning_tokens},
                "total_tokens": counted.input_tokens + counted.output_tokens,
            },
        )
        return job

    def _write(self, lines: Sequence[dict[str, Any]], job: Job, kind: str) -> str | None:
        """Write a batch's answers as a JSONL file. There is none when there are no lines."""
        if not lines:
            return None
        content = "".join(jsonio.dumps(line) + "\n" for line in lines)
        stored = self.files.put(
            content.encode(),
            filename=f"batch_{job.id}_{kind}.jsonl",
            content_type="application/jsonl",
            purpose="batch_output",
        )
        return stored.id

    def _missing(self, request_id: str, what: str, identifier: str) -> Response:
        return errors.error_response(
            ErrorKind.INVALID_REQUEST,
            f"Could not find the {what} with id '{identifier}'.",
            status=404,
            request_id=request_id,
        )

    def _read_create(self, request: IncomingRequest) -> BatchRequest:
        """Read the request that creates a batch: its file of lines, and what they call."""
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        endpoint = str(body.get("endpoint", ""))
        if endpoint not in ENDPOINTS:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST,
                "endpoint must be one of: " + ", ".join(sorted(ENDPOINTS)) + ".",
            )
        input_file_id = str(body.get("input_file_id", ""))
        stored = self.files.get(input_file_id) if input_file_id else None
        if stored is None:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST,
                f"No file with id '{input_file_id}' was uploaded to this mock.",
            )
        lines = read_lines(stored.data)
        refused = self._refused(request.label, lines)
        raw = body.get("metadata")
        metadata: dict[str, Any] = raw if isinstance(raw, dict) else {}
        return BatchRequest(
            protocol=self.name,
            operation="create",
            carries_tokens=False,
            batch=BatchInput(
                endpoint=endpoint,
                completion_window=str(body.get("completion_window", "24h")),
                input_file_id=input_file_id,
                metadata={str(key): str(value) for key, value in metadata.items()},
                lines=lines,
                refused=refused,
                shapes=shapes_of(self.shape_keys, request.label, _described(lines, refused)),
            ),
            # A directive for the whole batch may sit in the request's metadata.
            body_markers=(metadata,),
        )


def _refused_line(
    line: Mapping[str, Any], why: tuple[str, bool] | str
) -> tuple[dict[str, Any], None, bool]:
    """The line of a model the provider does not serve, or of no model, as its endpoint would
    answer it."""
    endpoint = ENDPOINTS[str(line["url"])]
    if isinstance(why, str):
        status = 400
        body = endpoint.error_body(ErrorKind.INVALID_REQUEST, why)
    else:
        text, missing_model = why
        if missing_model:
            response = errors.missing_model(
                text, request_id=token_hex(), responses=endpoint is _RESPONSES
            )
        else:
            response = errors.error_response(
                ErrorKind.INVALID_REQUEST, text, status=404, request_id=token_hex()
            )
        status, body = response.status, json.loads(response.body)
    return _failed(str(line.get("custom_id")), status, body), None, False


def read_lines(data: bytes) -> tuple[Any, ...]:
    """The lines of an input file, each as the JSON it holds; one that is not JSON is None."""
    lines: list[Any] = []
    for raw in data.decode("utf-8", "replace").splitlines():
        if not raw.strip():
            continue
        try:
            lines.append(json.loads(raw))
        except ValueError:
            lines.append(None)
    return tuple(lines)


def _describe(line: Mapping[str, Any], endpoint: _Endpoint) -> RequestDescription:
    body = line.get("body")
    return endpoint.describe(
        endpoint.name, endpoint.operation, body if isinstance(body, dict) else {}
    )


def _described(
    lines: Sequence[Any], refused: Mapping[int, object]
) -> Iterator[tuple[int, RequestDescription]]:
    """The lines of a batch that will be answered and can be read, by position."""
    for number, line in enumerate(lines):
        if number in refused or not isinstance(line, dict):
            continue
        endpoint = ENDPOINTS.get(str(line.get("url", "")))
        if endpoint is None:
            continue
        try:
            description = _describe(line, endpoint)
        except RefusedError:
            continue
        yield number, description


def answer_line(
    line: Any,
    defaults: Mapping[str, object] | None = None,
    shaped: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Usage | None, bool]:
    """Answer one line of an input file as a request to its endpoint would be answered.

    Returns the line to write to the batch's files, the usage it counts, and whether it
    succeeded: a success goes to the output file, anything else to the error file. `defaults`
    is the server's, merged under the line's own directive. `shaped` is the content that
    answers the line in the shape it forces, used where it carries no directive.
    """
    if not isinstance(line, dict):
        return _broken("The line is not a JSON object."), None, False
    custom_id = str(line.get("custom_id"))
    endpoint = ENDPOINTS.get(str(line.get("url", "")))
    if endpoint is None:
        text = f"stuntllm answers no batch line for url '{line.get('url')}'."
        return (
            _failed(custom_id, 404, errors.error_body(ErrorKind.INVALID_REQUEST, text)),
            None,
            False,
        )
    plan = _plan_for(line, endpoint, defaults, shaped)
    if isinstance(plan, tuple):
        kind, text = plan
        refused = endpoint.error_body(kind, text)
        return _failed(custom_id, ERROR_STATUS[kind], refused), None, False
    if plan.error is None or plan.error is ErrorKind.CONTENT_FILTER:
        response = endpoint.encode(plan)
        return _line(custom_id, response.status, json.loads(response.body)), plan.usage, True
    # A test may name Anthropic's 529; OpenAI's formats answer an overload with 503.
    status = 503 if plan.error is ErrorKind.OVERLOADED else plan.error_status
    error = endpoint.error_body(plan.error, plan.error_message)
    return _failed(custom_id, status or endpoint.table[plan.error][0], error), None, False


def _plan_for(
    line: Mapping[str, Any],
    endpoint: _Endpoint,
    defaults: Mapping[str, object] | None,
    shaped: dict[str, Any] | None,
) -> ResponsePlan | tuple[ErrorKind, str]:
    """The plan for a line, or the error that stopped it from being read."""
    try:
        description = _describe(line, endpoint)
        resolved = resolve_directive(body=description.body_markers, defaults=defaults)
        under = under_shape(resolved, shaped, defaults)
        if under is not resolved:
            description = description.model_copy(update={"shaped": True})
            resolved = under
        return build_plan(resolved.directive, description, channel=resolved.channel)
    except RefusedError as exc:
        return exc.kind, exc.message
    except DirectiveError as exc:
        return ErrorKind.INVALID_REQUEST, str(exc)


def _line(custom_id: str, status: int, body: Any) -> dict[str, Any]:
    return {
        "id": f"batch_req_{token_hex()}",
        "custom_id": custom_id,
        "response": {"status_code": status, "request_id": f"req_{token_hex()}", "body": body},
        "error": None,
    }


def _failed(custom_id: str, status: int, body: Mapping[str, Any]) -> dict[str, Any]:
    return _line(custom_id, status, dict(body))


def _broken(message: str) -> dict[str, Any]:
    return {
        "id": f"batch_req_{token_hex()}",
        "custom_id": None,
        "response": None,
        "error": {"code": "invalid_json", "message": message, "param": None, "line": None},
    }
