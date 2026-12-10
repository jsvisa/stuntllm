"""core.jobs: jobs move by directives and by time; files are kept until they are gone."""

import pytest

from stuntllm.core.directives import DirectiveError, parse_directive
from stuntllm.core.jobs import FileStore, Job, JobBoard, JobState, StoredFile


class Clock:
    """A clock a test moves by hand."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def board(clock: Clock | None = None, wall: Clock | None = None) -> JobBoard:
    numbers = iter(range(1, 1000))
    return JobBoard(
        clock=clock or Clock(),
        wall=wall or Clock(1_700_000_000),
        token=lambda: f"{next(numbers):032x}",
    )


def states(
    jobs: JobBoard, job: Job, looks: int, directive: dict[str, object] | None = None
) -> list[JobState]:
    """The job's state as each of the next `looks` status requests finds it."""
    seen = []
    for _ in range(looks):
        job = jobs.look(job, parse_directive(directive) if directive else None)
        seen.append(job.state)
    return seen


# --- a job on its own ---


def test_a_new_job_is_in_progress_and_completes_on_the_first_look() -> None:
    jobs = board()
    job = jobs.create("video", payload={"prompt": "a cat"})
    assert (job.state, job.destination, job.polls_left, job.ready_at) == (
        JobState.IN_PROGRESS,
        JobState.COMPLETED,
        0,
        None,
    )
    assert job.ended is False
    assert job.id == "0" * 31 + "1"
    assert job.created_at == job.entered[JobState.IN_PROGRESS] == 1_700_000_000
    assert states(jobs, job, 2) == [JobState.COMPLETED, JobState.COMPLETED]
    assert job.ended is True
    assert job.since(JobState.COMPLETED) == 1_700_000_000


def test_pending_with_polls_stays_in_progress_for_that_many_looks() -> None:
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "pending", "polls": 3}))
    assert states(jobs, job, 5) == [
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
        JobState.COMPLETED,
        JobState.COMPLETED,
    ]


def test_pending_alone_holds_a_job_until_it_is_given_another_course() -> None:
    """A `pending` with neither `polls` nor `pending_ms` holds a job: it heads nowhere, and
    however many requests ask for it, with no directive or with the same one again, it stays in
    progress until a directive says how it ends."""
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "pending"}))
    assert (job.destination, job.polls_left, job.ready_at) == (None, 0, None)
    assert states(jobs, job, 5) == [JobState.IN_PROGRESS] * 5
    assert states(jobs, job, 3, {"job": "pending"}) == [JobState.IN_PROGRESS] * 3
    assert states(jobs, job, 1, {"job": "fail", "job_error": "quota"}) == [JobState.FAILED]
    assert (job.error, job.ended) == ("quota", True)
    # The other course may be asked for with polls of its own.
    job = jobs.create("batch", directive=parse_directive({"job": "pending"}))
    assert states(jobs, job, 2, {"job": "complete", "polls": 2}) == [JobState.IN_PROGRESS] * 2
    assert states(jobs, job, 1) == [JobState.COMPLETED]


def test_pending_alone_holds_a_job_from_the_request_that_carries_it() -> None:
    """Given on a status request, `pending` alone holds the job from that request on, whatever
    it was heading for."""
    jobs = board()
    job = jobs.create("batch")
    assert states(jobs, job, 1, {"job": "pending"}) == [JobState.IN_PROGRESS]
    assert states(jobs, job, 3) == [JobState.IN_PROGRESS] * 3
    assert states(jobs, job, 1, {"job": "expire"}) == [JobState.EXPIRED]
    # A job heading for an ending, with polls to come, is held by it in the same way.
    job = jobs.create("batch", directive=parse_directive({"job": "fail", "polls": 3}))
    assert states(jobs, job, 1, {"job": "pending"}) == [JobState.IN_PROGRESS]
    assert states(jobs, job, 4) == [JobState.IN_PROGRESS] * 4
    assert job.destination is None


def test_a_count_or_a_time_on_a_held_job_is_waited_for_and_the_job_stays_held() -> None:
    """`polls` and `pending_ms` keep their meaning on a job that is heading nowhere: the job
    waits for them as any other does, and when they are spent it is heading nowhere still."""
    clock = Clock(10.0)
    jobs = board(clock)
    job = jobs.create("batch", directive=parse_directive({"job": "pending"}))
    assert states(jobs, job, 1, {"job": "pending", "polls": 2}) == [JobState.IN_PROGRESS]
    assert (job.polls_left, job.destination) == (1, None)
    assert states(jobs, job, 3) == [JobState.IN_PROGRESS] * 3
    asked = {"job": "pending", "pending_ms": 500}
    assert states(jobs, job, 1, asked) == [JobState.IN_PROGRESS]
    assert (job.ready_at, job.destination) == (10.5, None)
    clock.advance(60)
    assert states(jobs, job, 2) == [JobState.IN_PROGRESS] * 2


def test_a_held_job_can_be_cancelled_and_still_expires() -> None:
    """A cancel ends a job that no directive would, and so does an expiry time the board was
    given."""
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "pending"}))
    assert states(jobs, job, 3) == [JobState.IN_PROGRESS] * 3
    assert jobs.cancel(job).state is JobState.CANCELLING
    assert states(jobs, job, 1) == [JobState.CANCELLED]
    wall = Clock(1_000)
    jobs = board(wall=wall)
    job = jobs.create("batch", directive=parse_directive({"job": "pending"}), expires_at=2_000)
    assert states(jobs, job, 2) == [JobState.IN_PROGRESS] * 2
    wall.advance(1_000)
    assert states(jobs, job, 1) == [JobState.EXPIRED]


def test_polls_alone_means_nothing() -> None:
    """The delay keys belong to `job`: on their own they do not hold a job back."""
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"polls": 5}))
    assert states(jobs, job, 1) == [JobState.COMPLETED]


@pytest.mark.parametrize(
    ("step", "state"), [("fail", JobState.FAILED), ("expire", JobState.EXPIRED)]
)
def test_a_job_can_fail_or_expire_at_once_or_after_polls(step: str, state: JobState) -> None:
    jobs = board()
    at_once = jobs.create("batch", directive=parse_directive({"job": step}))
    later = jobs.create("batch", directive=parse_directive({"job": step, "polls": 2}))
    assert states(jobs, at_once, 1) == [state]
    assert states(jobs, later, 3) == [JobState.IN_PROGRESS, JobState.IN_PROGRESS, state]
    assert (later.since(state), later.ended) == (1_700_000_000, True)


def test_a_failed_job_says_what_the_test_told_it_to() -> None:
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "fail"}))
    assert states(jobs, job, 1) == [JobState.FAILED]
    assert job.error is None
    job = jobs.create("batch", directive=parse_directive({"job": "fail", "job_error": "nope"}))
    states(jobs, job, 1)
    assert job.error == "nope"


def test_pending_keeps_the_course_and_the_error_it_was_given() -> None:
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "fail", "job_error": "boom"}))
    assert states(jobs, job, 2, {"job": "pending", "polls": 2}) == [
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
    ]
    assert states(jobs, job, 1) == [JobState.FAILED]
    assert job.error == "boom"


# --- a directive on a status request ---


def test_a_status_request_decides_what_it_finds() -> None:
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "pending", "polls": 10}))
    assert states(jobs, job, 1, {"job": "complete"}) == [JobState.COMPLETED]

    job = jobs.create("batch", directive=parse_directive({"job": "pending", "polls": 10}))
    assert states(jobs, job, 1, {"job": "fail", "job_error": "quota"}) == [JobState.FAILED]
    assert job.error == "quota"

    job = jobs.create("batch")
    assert states(jobs, job, 1, {"job": "expire"}) == [JobState.EXPIRED]

    job = jobs.create("batch")
    assert states(jobs, job, 2, {"job": "pending", "polls": 2}) == [
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
    ]
    assert states(jobs, job, 1) == [JobState.COMPLETED]


def test_asking_again_for_the_same_thing_does_not_restart_a_job() -> None:
    """A client that carries one directive in its URL or header gets the job ended on schedule."""
    jobs = board()
    directive = {"job": "pending", "polls": 2}
    job = jobs.create("batch")
    assert states(jobs, job, 3, directive) == [
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
        JobState.COMPLETED,
    ]
    # And from the start, on the request that creates the job.
    job = jobs.create("batch", directive=parse_directive(directive))
    assert states(jobs, job, 4, directive) == [JobState.IN_PROGRESS] * 2 + [JobState.COMPLETED] * 2


def test_an_ended_job_stays_where_it_ended() -> None:
    jobs = board()
    job = jobs.create("batch")
    states(jobs, job, 1)
    assert states(jobs, job, 1, {"job": "fail"}) == [JobState.COMPLETED]
    assert job.since(JobState.FAILED) is None


# --- time ---


def test_pending_ms_holds_a_job_until_the_clock_has_passed() -> None:
    clock = Clock(10.0)
    jobs = board(clock)
    job = jobs.create("video", directive=parse_directive({"job": "pending", "pending_ms": 500}))
    assert (job.polls_left, job.ready_at) == (1, 10.5)
    assert states(jobs, job, 3) == [
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
        JobState.IN_PROGRESS,
    ]
    clock.advance(0.4)
    assert states(jobs, job, 1) == [JobState.IN_PROGRESS]
    clock.advance(0.2)
    assert states(jobs, job, 1) == [JobState.COMPLETED]


def test_polls_and_time_both_have_to_be_spent() -> None:
    clock = Clock(10.0)
    jobs = board(clock)
    job = jobs.create(
        "video", directive=parse_directive({"job": "pending", "polls": 2, "pending_ms": 1000})
    )
    assert (
        states(jobs, job, 3) == [JobState.IN_PROGRESS] * 3
    )  # the polls are spent, the time is not
    clock.advance(1.5)
    assert states(jobs, job, 1) == [JobState.COMPLETED]


def test_a_job_still_in_progress_at_its_expiry_time_expires() -> None:
    wall = Clock(1_000)
    jobs = board(wall=wall)
    job = jobs.create(
        "batch", directive=parse_directive({"job": "pending", "polls": 50}), expires_at=2_000
    )
    assert states(jobs, job, 2) == [JobState.IN_PROGRESS] * 2
    wall.advance(3_600)
    assert states(jobs, job, 1) == [JobState.EXPIRED]
    assert job.since(JobState.EXPIRED) == 4_600


def test_an_ended_job_does_not_expire() -> None:
    wall = Clock(1_000)
    jobs = board(wall=wall)
    job = jobs.create("batch", expires_at=2_000)
    assert states(jobs, job, 1) == [JobState.COMPLETED]
    wall.advance(5_000)
    assert states(jobs, job, 1) == [JobState.COMPLETED]


# --- cancelling ---


def test_cancel_is_seen_cancelling_then_cancelled() -> None:
    jobs = board()
    job = jobs.create("batch", directive=parse_directive({"job": "pending", "polls": 10}))
    assert jobs.cancel(job).state is JobState.CANCELLING
    assert job.ended is False
    assert states(jobs, job, 1, {"job": "complete"}) == [JobState.CANCELLED]
    assert states(jobs, job, 1) == [JobState.CANCELLED]


def test_an_ended_job_cannot_be_cancelled() -> None:
    jobs = board()
    job = jobs.create("batch")
    states(jobs, job, 1)
    assert jobs.cancel(job).state is JobState.COMPLETED


# --- the board ---


def test_the_board_finds_jobs_by_id_and_by_kind_oldest_first() -> None:
    jobs = board()
    first = jobs.create("batch")
    second = jobs.create("video")
    third = jobs.create("batch")
    assert len(jobs) == 3
    assert jobs.get(second.id) is second
    assert jobs.get("nope") is None
    assert jobs.all() == [first, second, third]
    assert jobs.all("batch") == [first, third]


def test_drop_and_reset() -> None:
    jobs = board()
    job = jobs.create("batch")
    assert jobs.drop(job.id) is job
    assert (jobs.drop(job.id), jobs.get(job.id)) == (None, None)
    jobs.create("batch")
    jobs.reset()
    assert len(jobs) == 0


def test_a_job_counts_its_looks_and_one_nobody_asked_about_has_none() -> None:
    jobs = board()
    job = jobs.create("video", payload={"prompt": "a cat"})
    assert job.looks == 0
    jobs.look(job, parse_directive({"job": "complete", "polls": 1}))
    assert (job.looks, job.state) == (1, JobState.IN_PROGRESS)
    jobs.look(job)
    assert (job.looks, job.state) == (2, JobState.COMPLETED)
    jobs.look(job)
    assert (job.looks, job.state) == (3, JobState.COMPLETED)


def test_ids_are_tokens_by_default() -> None:
    job = JobBoard().create("batch")
    assert len(job.id) == 32
    assert set(job.id) <= set("0123456789abcdef")


def test_a_bad_job_step_is_refused() -> None:
    with pytest.raises(DirectiveError, match="job"):
        parse_directive({"job": "delete"})
    with pytest.raises(DirectiveError, match="polls"):
        parse_directive({"job": "pending", "polls": -1})
    with pytest.raises(DirectiveError, match="pending_ms"):
        parse_directive({"pending_ms": "soon"})


# --- files ---


def test_a_file_is_kept_and_read_back_byte_for_byte() -> None:
    files = FileStore(wall=Clock(1_700_000_000))
    stored = files.put(
        b'{"a":1}\n', filename="batch.jsonl", content_type="application/jsonl", purpose="batch"
    )
    assert stored.id.startswith("file-")
    assert files.get(stored.id) == StoredFile(
        id=stored.id,
        data=b'{"a":1}\n',
        filename="batch.jsonl",
        content_type="application/jsonl",
        purpose="batch",
        created_at=1_700_000_000,
        expires_at=None,
    )
    assert files.get("file-nope") is None


def test_files_are_listed_oldest_first_dropped_and_forgotten() -> None:
    numbers = iter(range(1, 100))
    files = FileStore(token=lambda: f"{next(numbers):032x}")
    files.put(b"a")
    files.put(b"b")
    assert [stored.data for stored in files.all()] == [b"a", b"b"]
    assert len(files) == 2
    assert files.drop(files.all()[0].id) is not None
    assert [stored.data for stored in files.all()] == [b"b"]
    files.reset()
    assert files.all() == []


def test_a_file_is_gone_once_it_expires() -> None:
    wall = Clock(1_000)
    files = FileStore(wall=wall)
    kept = files.put(b"kept")
    brief = files.put(b"brief", expires_at=1_100)
    assert (files.get(kept.id), files.get(brief.id)) == (kept, brief)
    wall.advance(100)
    assert (files.get(kept.id), files.get(brief.id)) == (kept, None)
    assert files.all() == [kept]


def test_a_file_may_choose_its_id_and_its_prefix() -> None:
    assert FileStore(prefix="f_").put(b"x").id.startswith("f_")
    assert FileStore().put(b"x", file_id="file-chosen").id == "file-chosen"
    assert FileStore().put(b"x").content_type == "application/octet-stream"
