"""What Bedrock's asynchronous work shares: its ARNs, its times, its pages and its tokens.

`core.jobs` has one vocabulary for where a job is. Two services run asynchronous work, the
`bedrock` service's model invocation jobs and the `bedrock-runtime` service's asynchronous
invocations, and each says a job's state in its own words. This is a library in the sense of
the design: a codec imports it, and never another codec.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from stuntllm.core.directives import Directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import Job, JobBoard, JobState
from stuntllm.core.plan import RequestDescription
from stuntllm.protocols.base import IncomingRequest, RefusedError

ACCOUNT = "000000000000"
"""The account an ARN of the mock names: there is no real one behind it."""

DEFAULT_REGION = "us-east-1"
"""The region an ARN names when the request's signature names none."""

DEFAULT_LIMIT = 100
"""How much asynchronous work a page of a list holds unless fewer are asked for."""

MAX_RESULTS = 1000
"""The most a page holds, as both services' models say."""

TOKEN = "clientRequestToken"
"""The member of a create request that makes a repeated request the same request."""


def region_of(request: IncomingRequest) -> str:
    """The region a signed request names in its SigV4 credential."""
    for part in (request.header("authorization") or "").split():
        if part.startswith("Credential="):
            fields = part.removeprefix("Credential=").split("/")
            if len(fields) > 3 and fields[2]:
                return fields[2]
    return DEFAULT_REGION


def arn(service: str, resource: str, region: str) -> str:
    """An ARN in the mock's account."""
    return f"arn:aws:{service}:{region}:{ACCOUNT}:{resource}"


def model_arn(model_id: str, region: str) -> str:
    """The ARN of the model a request names: itself when it is already an ARN, else the ARN of
    a foundation model of that id."""
    if model_id.startswith("arn:"):
        return model_id
    return arn("bedrock", f"foundation-model/{model_id}", region)


def iso8601(seconds: int | None) -> str | None:
    """A time as both services write it: ISO 8601 to the second, and nothing for none."""
    if seconds is None:
        return None
    return datetime.fromtimestamp(seconds, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def epoch(text: str) -> int | None:
    """The moment an ISO 8601 time names, in seconds since the epoch; None when it names none.
    A time without a zone is read as UTC."""
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp())


def since(job: Job, *states: JobState) -> int | None:
    """When the job first entered one of `states`, or None if it entered none."""
    return next((at for state in states if (at := job.since(state)) is not None), None)


def times(job: Job) -> dict[str, Any]:
    """When a job was submitted, last changed and ended, as both services write them. `endTime`
    is None until the job has ended."""
    ended = job.state if job.ended else None
    return {
        "submitTime": iso8601(job.created_at),
        "lastModifiedTime": iso8601(max(job.entered.values(), default=job.created_at)),
        "endTime": iso8601(job.since(ended)) if ended is not None else None,
    }


def identifier_of(arn_text: str) -> str:
    """The id in an ARN, or the identifier itself when it is the id alone."""
    return arn_text.rsplit("/", 1)[-1]


# --- one page of a list ---


class ListRequest(RequestDescription):
    """A request for one page of a service's asynchronous work, with what the page needs."""

    region: str = DEFAULT_REGION
    status: str = ""
    name: str = ""
    """The filters: the status a job must have, the text its name must hold where the service
    asks that."""
    token: str = ""
    limit: int = DEFAULT_LIMIT
    ascending: bool = False
    after: int | None = None
    before: int | None = None
    """The bounds: when a job must have been submitted, at or after and at or before."""


class LookupRequest(RequestDescription):
    """A request for one piece of asynchronous work, by what its path names it."""

    region: str = DEFAULT_REGION
    identifier: str = ""
    """Its ARN, as the service's path carries it."""


def read_list(request: IncomingRequest, protocol: str) -> ListRequest:
    """Read a request for a page: its filters, its page and its order.

    The names of the query are matched without regard to case, as the services' models say of
    every member.
    """
    query = {key.lower(): value for key, value in request.query}
    limit = query.get("maxresults", "")
    token = query.get("nexttoken", "")
    if token and offset_of(token) is None:
        raise RefusedError(
            ErrorKind.INVALID_REQUEST, f"nextToken '{token}' is not one this mock gave."
        )
    return ListRequest(
        protocol=protocol,
        operation=request.operation,
        carries_tokens=False,
        region=region_of(request),
        status=query.get("statusequals", ""),
        name=query.get("namecontains", ""),
        token=token,
        limit=int(limit) if limit.isdigit() and 0 < int(limit) <= MAX_RESULTS else DEFAULT_LIMIT,
        ascending=query.get("sortorder", "Descending") == "Ascending",
        after=_bound(query, "submittimeafter", "submitTimeAfter"),
        before=_bound(query, "submittimebefore", "submitTimeBefore"),
    )


def _bound(query: dict[str, str], key: str, member: str) -> int | None:
    """The moment a page's time bound names, or None when the page names none. `key` is the
    bound's name as the server lower-cased it, `member` its name as the service does."""
    if not query.get(key):
        return None
    seconds = epoch(query[key])
    if seconds is None:
        raise RefusedError(ErrorKind.INVALID_REQUEST, f"{member} must be an ISO 8601 time")
    return seconds


def window(jobs: list[Job], listed: ListRequest) -> tuple[list[Job], str | None]:
    """One page of `jobs`, the oldest first: the newest first unless ascending order is asked
    for, only those submitted in the page's bounds, and as many as it holds. The second item is
    the token of the next page, None when there is none."""
    ordered = jobs if listed.ascending else jobs[::-1]
    if listed.after is not None:
        ordered = [job for job in ordered if job.created_at >= listed.after]
    if listed.before is not None:
        ordered = [job for job in ordered if job.created_at <= listed.before]
    return page(ordered, listed.token, listed.limit)


def offset_of(token: str) -> int | None:
    """Where a page token says a list continues, or None when it is no token this gave."""
    if not token.startswith("page-") or not token[5:].isdigit():
        return None
    return int(token[5:])


def page(items: list[Any], token: str, limit: int) -> tuple[list[Any], str | None]:
    """One page of a list from where its token says: the items of the page, and the token of
    the next one, None when there is none."""
    start = offset_of(token) or 0
    shown, rest = items[start : start + limit], items[start + limit :]
    return shown, f"page-{start + len(shown)}" if rest else None


# --- the idempotency token ---


class Tokens:
    """The job each idempotency token made, by token.

    Both services take a `clientRequestToken` with a create request. A create that repeats one
    the mock has already made a job from is answered with that job, as such a token asks.
    """

    def __init__(self) -> None:
        self._made: dict[str, str] = {}

    def job_id(self, body: Mapping[str, Any]) -> str | None:
        """The id of the job a body's token made, or None when it names none or made none."""
        token = body.get(TOKEN)
        return self._made.get(str(token)) if token else None

    def keep(self, body: Mapping[str, Any], job_id: str) -> None:
        """Remember that a body's token made the job of `job_id`."""
        token = body.get(TOKEN)
        if token:
            self._made[str(token)] = job_id

    def clear(self) -> None:
        """Forget every token."""
        self._made.clear()


def start(
    board: JobBoard, kind: str, body: dict[str, Any], directive: Directive, tokens: Tokens
) -> Job:
    """The job a create request stands for: the one its token made before, if that job is still
    there, or a new one whose course a directive sets."""
    made = tokens.job_id(body)
    job = board.get(made) if made is not None else None
    if job is not None and job.kind == kind:
        return job
    job = board.create(kind, payload=body, directive=directive)
    tokens.keep(body, job.id)
    return job
