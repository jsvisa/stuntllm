"""Anthropic Message Batches: `/v1/messages/batches`.

A batch carries its requests in its own body, each a Messages request with the directive for
its answer in the last user turn. Once the batch ends, every request is answered as the
Messages API would answer it, through the shared `anthropic_compat` library, and the results
are a JSONL stream with one line a request.

A batch is a job in the sense of `core.jobs`. A directive on a request that names it says how
it ends; with none it ends, completed, on the first request that asks for it. The directive
cannot sit in the body, which is the requests themselves: each has its own.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from stuntllm.core import jsonio, models
from stuntllm.core.directives import DirectiveError, channel_of, resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import Job, JobBoard, JobState
from stuntllm.core.plan import (
    RequestDescription,
    ResponsePlan,
    ToolCallBlock,
    arguments_problem,
    build_plan,
    token_hex,
)
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers, message
from stuntllm.protocols.anthropic_compat.request import describe
from stuntllm.protocols.base import (
    Codec,
    IncomingRequest,
    RefusedError,
    Route,
    json_response,
    shapes_of,
    under_shape,
)
from stuntllm.specs import anthropic_messages as messages_spec

LIFETIME = 24 * 60 * 60
"""A batch expires, and its processing ends, this many seconds after it was created."""

DEFAULT_LIMIT = 20
"""How many batches a page of the list holds unless more are asked for."""

RESULTS_TYPE = "application/x-ndjson"
"""The content type the results are sent with, one JSON object a line."""

FAILED_MESSAGE = "The batch failed while it was being processed."

COUNTED = ("processing", "succeeded", "errored", "canceled", "expired")


class BatchInput(BaseModel):
    """The requests of a batch as they were read: each a `custom_id` and its parameters."""

    model_config = models.STRICT

    requests: tuple[tuple[str | None, dict[str, Any] | None], ...]
    refused: dict[int, tuple[str, bool] | str] = Field(default_factory=dict)
    """The requests the provider's plain route would refuse for their model, by position: what
    `Codec.line_refusal` says of the model, or the schema's problem with it."""
    shapes: dict[int, dict[str, Any]] = Field(default_factory=dict)
    """The content that fills each request that forces a shape, by position, made with the
    batch (`base.shapes_of`)."""


class BatchRequest(RequestDescription):
    """A request to the Message Batches API, with what its answer needs."""

    batch_id: str = ""
    after_id: str = ""
    before_id: str = ""
    limit: int = DEFAULT_LIMIT
    requests: BatchInput | None = None


@dataclass(frozen=True)
class Results:
    """What ending a batch produced."""

    lines: tuple[bytes, ...]
    """Each result line as it is sent. A Message kept as objects would take many times the room,
    and hold its own copy of a tool's input, which the lines of a batch may share."""
    errored: int


ENDED_IN: dict[JobState, str] = {
    JobState.COMPLETED: "succeeded",
    JobState.FAILED: "errored",
    JobState.EXPIRED: "expired",
    JobState.CANCELLED: "canceled",
}
"""The count a batch's requests go to when it ends in each way."""


def batch_object(job: Job) -> dict[str, Any]:
    """The MessageBatch object of a job.

    While a batch is in progress every request counts as processing; once it ends each counts
    once, by how it ended.
    """
    state = job.state
    total = len(job.payload.requests)
    counts: dict[str, int] = dict.fromkeys(COUNTED, 0)
    if state in (JobState.IN_PROGRESS, JobState.CANCELLING):
        counts["processing"] = total
        ended: JobState | None = None
    else:
        ended = state
        counts[ENDED_IN[state]] = total
    if state is JobState.COMPLETED:
        counts["errored"] = job.result.errored if isinstance(job.result, Results) else 0
        counts["succeeded"] = total - counts["errored"]
    cancelling = job.since(JobState.CANCELLING)
    body: dict[str, Any] = {
        "id": f"msgbatch_{job.id}",
        "type": "message_batch",
        "processing_status": "ended"
        if ended is not None
        else "canceling"
        if state is JobState.CANCELLING
        else "in_progress",
        "request_counts": counts,
        "ended_at": answers.rfc3339(job.entered.get(ended, job.created_at))
        if ended is not None
        else None,
        "created_at": answers.rfc3339(job.created_at),
        "expires_at": answers.rfc3339(job.expires_at) if job.expires_at is not None else None,
        "cancel_initiated_at": answers.rfc3339(cancelling) if cancelling is not None else None,
        "results_url": f"/v1/messages/batches/msgbatch_{job.id}/results" if ended else None,
    }
    return body


def _describe(params: Mapping[str, Any]) -> RequestDescription:
    model = params.get("model")
    return describe(
        "anthropic_messages", "messages", model if isinstance(model, str) else "", params
    )


def _described(
    requests: Sequence[tuple[str | None, dict[str, Any] | None]],
    refused: Mapping[int, object],
) -> Iterator[tuple[int, RequestDescription]]:
    """The requests of a batch that will be answered and can be read, by position."""
    for number, (_, params) in enumerate(requests):
        if params is None or number in refused:
            continue
        try:
            description = _describe(params)
        except RefusedError:
            continue
        yield number, description


def answer_request(
    custom_id: str | None,
    params: dict[str, Any] | None,
    defaults: Mapping[str, object] | None = None,
    shaped: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer one request of a batch as the Messages API would answer it.

    The line is `{"custom_id": ..., "result": ...}`: a succeeded result carries the Message, an
    errored one the error the request asked for. `defaults` is the server's, merged under the
    line's own directive. `shaped` is the content that answers the request in the shape it
    forces, used where it carries no directive.
    """
    if params is None:
        return _errored(custom_id, "invalid_request_error", "The request has no parameters.")
    try:
        description = _describe(params)
        resolved = resolve_directive(body=description.body_markers, defaults=defaults)
        resolved = under_shape(resolved, shaped, defaults)
        plan = build_plan(resolved.directive, description, channel=resolved.channel)
        # A result carries a whole Message, whose tool use holds its input as an object.
        problem = arguments_problem(resolved.directive)
        if problem is not None and any(isinstance(b, ToolCallBlock) for b in plan.blocks):
            key = problem.partition(".")[0]
            blamed = channel_of(key, resolved.directive, resolved.channel, defaults)
            raise DirectiveError(problem, blamed)
    except RefusedError as exc:
        return _errored(custom_id, message.ERRORS[exc.kind][1], exc.message)
    except DirectiveError as exc:
        return _errored(custom_id, "invalid_request_error", str(exc))
    if plan.error is None or plan.error is ErrorKind.CONTENT_FILTER:
        return {
            "custom_id": custom_id,
            "result": {"type": "succeeded", "message": message.message(plan)},
        }
    _, type_ = message.ERRORS[plan.error]
    return _errored(custom_id, type_, plan.error_message or message.ERROR_MESSAGES[plan.error])


def _errored(custom_id: str | None, type_: str, text: str) -> dict[str, Any]:
    # `MessageBatchErroredResult.error` is a whole `ErrorResponse` (the SDK's type), the body the
    # Messages API answers an error with, not the error object inside it.
    error = {"type": "error", "error": {"type": type_, "message": text}}
    return {"custom_id": custom_id, "result": {"type": "errored", "error": error}}


def _refused_line(custom_id: str | None, why: tuple[str, bool] | str) -> dict[str, Any]:
    """The line of a model the provider does not serve, or of no model, as the Messages API
    would answer it."""
    if isinstance(why, str):
        return _errored(custom_id, "invalid_request_error", why)
    text, missing_model = why
    return _errored(custom_id, "not_found_error", f"model: {text}" if missing_model else text)


class AnthropicBatchesCodec(Codec):
    """Anthropic's Message Batches API: JSON in and out, the results as JSONL."""

    name: ClassVar[str] = "anthropic_batches"

    def __init__(self, jobs: JobBoard | None = None) -> None:
        self.jobs = jobs if jobs is not None else JobBoard()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/messages/batches", "create"),
            Route("GET", "/v1/messages/batches", "list"),
            Route("GET", "/v1/messages/batches/{batch_id}", "retrieve"),
            Route("GET", "/v1/messages/batches/{batch_id}/results", "results"),
            Route("POST", "/v1/messages/batches/{batch_id}/cancel", "cancel"),
            Route("DELETE", "/v1/messages/batches/{batch_id}", "delete"),
        )

    def names_model(self, request: IncomingRequest) -> bool:
        return False

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "create":
            return self._read_create(request)
        if request.operation == "list":
            query = dict(request.query)
            limit = query.get("limit", "")
            return BatchRequest(
                protocol=self.name,
                operation="list",
                carries_tokens=False,
                after_id=query.get("after_id", ""),
                before_id=query.get("before_id", ""),
                limit=int(limit) if limit.isdigit() and int(limit) > 0 else DEFAULT_LIMIT,
            )
        batch_id = request.params.get("batch_id", "")
        job = self.jobs.get(batch_id.removeprefix("msgbatch_"))
        ended = False
        if request.operation == "results" and job is not None:
            # The results are streamed once the batch has ended. When a directive on this
            # request is what ends it, the answer is sent whole instead.
            self.jobs.look(job)
            ended = job.ended
        return BatchRequest(
            protocol=self.name,
            operation=request.operation,
            carries_tokens=False,
            stream=ended,
            batch_id=batch_id,
        )

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, BatchRequest):
            raise TypeError("a Message Batches answer needs a Message Batches request")
        headers = answers.response_headers(plan.id)
        if request.requests is not None:
            created = self.jobs.create(
                "message_batch", payload=request.requests, directive=plan.directive
            )
            created.expires_at = created.created_at + LIFETIME
            return json_response(batch_object(created), headers)
        if request.operation == "list":
            return json_response(self._page(request), headers)
        job = self.jobs.get(request.batch_id.removeprefix("msgbatch_"))
        if job is None or job.kind != "message_batch":
            return answers.not_found("message_batch", plan.id)
        if request.operation == "cancel":
            # The answer to a cancel shows the batch canceling; the next look finds it ended.
            self.jobs.cancel(job)
        elif request.operation == "delete":
            if job.ended:
                self.jobs.drop(job.id)
                return json_response(
                    {"id": f"msgbatch_{job.id}", "type": "message_batch_deleted"}, headers
                )
            return answers.error_of(
                "invalid_request_error",
                "Message Batches can only be deleted once they've finished processing. "
                "If you'd like to delete an in-progress batch, you must first cancel it.",
                request_id=plan.id,
            )
        else:
            self.jobs.look(job, plan.directive)
        if request.operation == "results":
            if not job.ended:
                return answers.not_found("results", plan.id)
            return Response(
                status=200,
                headers=(("content-type", RESULTS_TYPE), *headers),
                body=_jsonl(self._results(job)),
            )
        return json_response(batch_object(self._with_results(job)), headers)

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        request = plan.request
        if not isinstance(request, BatchRequest):
            raise TypeError("a Message Batches answer needs a Message Batches request")
        job = self.jobs.get(request.batch_id.removeprefix("msgbatch_"))
        if job is None or not job.ended:
            return
        for line in self._results(job):
            yield line + b"\n"

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return answers.stream_headers(plan.id, RESULTS_TYPE)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return jsonio.dumps(message.error_body(kind)).encode() + b"\n"

    def error(
        self,
        kind: ErrorKind,
        text: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return answers.error_response(kind, text, status, retry_after, request_id=token_hex())

    def not_found(self, message: str) -> Response:
        return answers.missing(message, request_id=token_hex())

    def reset(self) -> None:
        self.jobs.reset()

    def _with_results(self, job: Job) -> Job:
        """A batch with its results made, once it has ended, so that its counts are the final
        ones."""
        if job.ended:
            self._results(job)
        return job

    def _results(self, job: Job) -> tuple[bytes, ...]:
        """The result line of every request of an ended batch, made once."""
        if not job.ended:
            return ()
        if job.result is None:
            requests = job.payload.requests
            if job.state is JobState.COMPLETED:
                refused = job.payload.refused
                shapes = job.payload.shapes
                lines: Iterable[dict[str, Any]] = (
                    _refused_line(custom_id, refused[number])
                    if number in refused
                    else answer_request(custom_id, params, self.defaults, shapes.get(number))
                    for number, (custom_id, params) in enumerate(requests)
                )
            elif job.state is JobState.FAILED:
                text = job.error or FAILED_MESSAGE
                lines = [_errored(custom_id, "api_error", text) for custom_id, _ in requests]
            else:
                kind = ENDED_IN[job.state]
                lines = [
                    {"custom_id": custom_id, "result": {"type": kind}} for custom_id, _ in requests
                ]
            job.result = _kept(lines)
        kept: tuple[bytes, ...] = job.result.lines
        return kept

    def _page(self, request: BatchRequest) -> dict[str, Any]:
        """One page of the batches, the most recently created first."""
        page = self.jobs.all("message_batch")
        for job in page:
            self.jobs.look(job)
        page.reverse()
        ids = [f"msgbatch_{job.id}" for job in page]
        if request.after_id in ids:
            page = page[ids.index(request.after_id) + 1 :]
        if request.before_id in ids:
            page = page[: ids.index(request.before_id)]
        shown, rest = page[: request.limit], page[request.limit :]
        return {
            "data": [batch_object(self._with_results(job)) for job in shown],
            "has_more": bool(rest),
            "first_id": f"msgbatch_{shown[0].id}" if shown else None,
            "last_id": f"msgbatch_{shown[-1].id}" if shown else None,
        }

    def _line_problem(
        self, label: str, params: Mapping[str, Any] | None
    ) -> tuple[str, bool] | str | None:
        """Why the Messages route of the create's provider would not answer a line's model;
        None when it would, with no provider declared, or for a line with no parameters."""
        if self.line_refusal is None or params is None:
            return None
        model = params.get("model")
        named = isinstance(model, str) and bool(model)
        why = self.line_refusal(label, "anthropic_messages", str(model) if named else "")
        if why is None and named:
            return None
        # The route holds the body to the schema first, then looks the model up.
        problems = messages_spec.validate(params)
        return problems[0] if problems else why

    def _read_create(self, request: IncomingRequest) -> BatchRequest:
        body = request.json
        requests = body.get("requests") if body is not None else None
        if not isinstance(requests, list):
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "the request body must hold a list of `requests`"
            )
        read: list[tuple[str | None, dict[str, Any] | None]] = []
        refused: dict[int, tuple[str, bool] | str] = {}
        for item in requests:
            if isinstance(item, dict):
                custom_id = item.get("custom_id")
                params = item.get("params")
                read.append(
                    (
                        str(custom_id) if custom_id is not None else None,
                        params if isinstance(params, dict) else None,
                    )
                )
            else:
                read.append((None, None))
            why = self._line_problem(request.label, read[-1][1])
            if why is not None:
                refused[len(read) - 1] = why
        return BatchRequest(
            protocol=self.name,
            operation="create",
            carries_tokens=False,
            requests=BatchInput(
                requests=tuple(read),
                refused=refused,
                shapes=shapes_of(self.shape_keys, request.label, _described(read, refused)),
            ),
        )


def _kept(lines: Iterable[dict[str, Any]]) -> Results:
    """The result lines written out one at a time, so that no two are held as objects."""
    written: list[bytes] = []
    errored = 0
    for line in lines:
        errored += line["result"]["type"] == "errored"
        written.append(jsonio.encoded(line))
    return Results(tuple(written), errored)


def _jsonl(lines: Sequence[bytes]) -> bytes:
    return b"".join(line + b"\n" for line in lines)
