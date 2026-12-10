"""The state machines of asynchronous work: jobs and uploaded files.

A video to generate, a batch to run: a provider takes the work and answers later, and a test
needs to move it along without waiting. The mock keeps each job in memory as a small state
machine.

A job starts in progress and ends completed, failed or expired; a cancel request ends it
cancelled. Two things move it:

- a directive on a request that names the job. `job` says how it ends, or with `pending` that
  it is not done yet; `polls` is how many more status requests find it in progress and
  `pending_ms` how long at least; `job_error` is what a failure says;
- time. Once its polls and its time are spent a job becomes what it was heading for, and one
  still in progress at its expiry time expires.

With no directive a job completes on the first request that asks for it. A `pending` with
neither `polls` nor `pending_ms` holds a job: it stays in progress until a later directive
gives it another course or it is cancelled.

Files are state too: an upload is kept and can be read back until it expires or is deleted.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from stuntllm.core.plan import token_hex

if TYPE_CHECKING:
    from stuntllm.core.directives import Directive


def epoch_seconds() -> int:
    return int(time.time())


class JobState(StrEnum):
    """Where a job is."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    EXPIRED = "expired"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"


OPEN = (JobState.IN_PROGRESS, JobState.CANCELLING)
"""The states a job moves on from."""

STATE_OF: dict[Literal["complete", "fail", "expire"], JobState] = {
    "complete": JobState.COMPLETED,
    "fail": JobState.FAILED,
    "expire": JobState.EXPIRED,
}
"""The state each ending of the `job` key names."""


@dataclass
class Job:
    """One asynchronous job and where it is."""

    id: str
    kind: str
    """What sort of job it is, as its codec names it: a codec may keep several sorts."""
    created_at: int
    """When the job was created, in seconds since the epoch."""
    state: JobState = JobState.IN_PROGRESS
    destination: JobState | None = JobState.COMPLETED
    """Where the job is heading while it is in progress. None when it is heading nowhere, which
    a `pending` with neither `polls` nor `pending_ms` makes of it: nothing then ends it but a
    directive, a cancel or its expiry time."""
    polls_left: int = 0
    """How many more status requests find the job in progress."""
    ready_at: float | None = None
    """The clock time from which the job may end; None when no time was asked for."""
    expires_at: int | None = None
    """When an unfinished job expires, in seconds since the epoch."""
    error: str | None = None
    """What a failed job says."""
    payload: Any = None
    """Whatever its codec keeps with the job, such as the request that started it."""
    result: Any = None
    """Whatever completing the job produced, for a codec that makes it lazily."""
    entered: dict[JobState, int] = field(default_factory=dict)
    """When the job entered each of its states, in seconds since the epoch."""
    course: tuple[str | int | None, ...] | None = None
    """The `job`, `polls` and `pending_ms` of the directive that last set the job's course."""
    looks: int = 0
    """How many status requests have looked at the job. A job nobody has asked about yet is
    not started as far as a client can tell, whatever its state."""

    @property
    def ended(self) -> bool:
        """Whether the job is in a state it does not move on from."""
        return self.state not in OPEN

    def since(self, state: JobState) -> int | None:
        """When the job entered `state`, or None if it never did."""
        return self.entered.get(state)


class JobBoard:
    """Every job the mock holds, each moved on by directives and by time."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], int] = epoch_seconds,
        token: Callable[[], str] = token_hex,
    ) -> None:
        """`clock` measures time passing and `wall` gives the time of day a job object
        reports; a test may replace either."""
        self._clock = clock
        self._wall = wall
        self._token = token
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(
        self,
        kind: str,
        payload: Any = None,
        directive: Directive | None = None,
        *,
        expires_at: int | None = None,
    ) -> Job:
        """A job that starts now. A directive on the request that creates it sets its course."""
        now = self._wall()
        job = Job(
            id=self._token(),
            kind=kind,
            created_at=now,
            payload=payload,
            expires_at=expires_at,
            entered={JobState.IN_PROGRESS: now},
        )
        self._script(job, directive)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self, kind: str | None = None) -> list[Job]:
        """Every job, the oldest first, or only those of one kind."""
        with self._lock:
            return [job for job in self._jobs.values() if kind is None or job.kind == kind]

    def drop(self, job_id: str) -> Job | None:
        """Take a job off the board, or None when there is none of that id."""
        with self._lock:
            return self._jobs.pop(job_id, None)

    def look(self, job: Job, directive: Directive | None = None) -> Job:
        """One status request's view of a job: what a directive does to it, then what time has.

        A job still in progress is shown in progress while it has polls left. Once they are
        spent, and its time has come, it becomes what it was heading for; one that is heading
        nowhere stays. A job that is still in progress at its expiry time expires, and one that
        was asked to cancel is cancelled.
        """
        job.looks += 1
        if job.state is JobState.IN_PROGRESS:
            self._script(job, directive)
            if job.expires_at is not None and self._wall() >= job.expires_at:
                self._enter(job, JobState.EXPIRED)
            elif job.polls_left > 0:
                job.polls_left -= 1
            elif job.destination is not None and (
                job.ready_at is None or self._clock() >= job.ready_at
            ):
                self._enter(job, job.destination)
        elif job.state is JobState.CANCELLING:
            self._enter(job, JobState.CANCELLED)
        return job

    def cancel(self, job: Job) -> Job:
        """Ask for a job to be cancelled: the next look at it finds it cancelled."""
        if job.state is JobState.IN_PROGRESS:
            self._enter(job, JobState.CANCELLING)
        return job

    def reset(self) -> None:
        """Forget every job."""
        with self._lock:
            self._jobs.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def _script(self, job: Job, directive: Directive | None) -> None:
        """Set a job's course from the `job` keys of a directive.

        Asking again for what a job is already doing does not restart it: a client that polls
        with the same directive in its URL or header sees the job end after the polls asked for.
        """
        if directive is None or directive.job is None:
            return
        if directive.job_error:
            job.error = directive.job_error
        course = (directive.job, directive.polls, directive.pending_ms)
        if job.course == course:
            return
        job.course = course
        if directive.job == "pending" and directive.polls is None and directive.pending_ms is None:
            # A pending with neither a count nor a time holds the job: it heads nowhere, so it
            # stays in progress until a directive gives it another course or it is cancelled.
            job.destination = None
            polls = 0
        elif directive.job == "pending":
            # Not done yet: the job keeps where it was heading. It stays in progress for the
            # count and until the time; a time alone comes with one look.
            polls = 1 if directive.polls is None else directive.polls
        else:
            job.destination = STATE_OF[directive.job]
            polls = 0 if directive.polls is None else directive.polls
        job.polls_left = polls
        job.ready_at = self._clock() + directive.pending_ms / 1000 if directive.pending_ms else None

    def _enter(self, job: Job, state: JobState) -> None:
        job.state = state
        job.entered.setdefault(state, self._wall())


@dataclass(frozen=True)
class StoredFile:
    """A file as kept: its bytes, and what the upload said about it."""

    id: str
    data: bytes
    filename: str = ""
    content_type: str = "application/octet-stream"
    purpose: str = ""
    created_at: int = 0
    expires_at: int | None = None
    """When the file is gone, in seconds since the epoch; None when it keeps."""


class FileStore:
    """Every file uploaded to the mock, in memory."""

    def __init__(
        self,
        *,
        wall: Callable[[], int] = epoch_seconds,
        token: Callable[[], str] = token_hex,
        prefix: str = "file-",
    ) -> None:
        """`prefix` starts every id the store gives a file; a test may replace the clocks."""
        self._wall = wall
        self._token = token
        self._prefix = prefix
        self._files: dict[str, StoredFile] = {}
        self._lock = threading.Lock()

    def put(
        self,
        data: bytes,
        *,
        filename: str = "",
        content_type: str = "application/octet-stream",
        purpose: str = "",
        expires_at: int | None = None,
        expires_in: int | None = None,
        file_id: str | None = None,
    ) -> StoredFile:
        """Keep a file; its id is made here unless one is given. It is kept until `expires_at`,
        or for `expires_in` seconds from now, or until it is deleted when neither is given."""
        now = self._wall()
        if expires_at is None and expires_in is not None:
            expires_at = now + expires_in
        stored = StoredFile(
            id=file_id if file_id is not None else self._prefix + self._token(),
            data=data,
            filename=filename,
            content_type=content_type or "application/octet-stream",
            purpose=purpose,
            created_at=now,
            expires_at=expires_at,
        )
        with self._lock:
            self._files[stored.id] = stored
        return stored

    def get(self, file_id: str) -> StoredFile | None:
        """A file by id, or None when there is none: it was never there, or it has expired or
        been deleted."""
        with self._lock:
            stored = self._files.get(file_id)
        if stored is None:
            return None
        if stored.expires_at is not None and self._wall() >= stored.expires_at:
            return None
        return stored

    def all(self) -> list[StoredFile]:
        """Every file that is still there, the oldest first."""
        return [stored for stored in self._snapshot() if self.get(stored.id) is not None]

    def drop(self, file_id: str) -> StoredFile | None:
        """Take a file off the store, or None when there is none of that id."""
        with self._lock:
            return self._files.pop(file_id, None)

    def reset(self) -> None:
        """Forget every file."""
        with self._lock:
            self._files.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._files)

    def _snapshot(self) -> list[StoredFile]:
        with self._lock:
            return list(self._files.values())
