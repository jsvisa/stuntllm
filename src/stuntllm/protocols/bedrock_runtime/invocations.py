"""What Bedrock's asynchronous work shares: its ARNs, its times and its pages.

`core.jobs` has one vocabulary for where a job is. Two services run asynchronous work, the
`bedrock` service's model invocation jobs and the `bedrock-runtime` service's asynchronous
invocations, and each says a job's state in its own words. A codec imports this library and
never another codec.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from stuntllm.core.jobs import Job, JobState
from stuntllm.protocols.base import IncomingRequest

ACCOUNT = "000000000000"
"""The account an ARN of the mock names: there is no real one behind it."""

DEFAULT_REGION = "us-east-1"
"""The region an ARN names when the request's signature names none."""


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
