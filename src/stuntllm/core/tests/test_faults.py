"""core.faults: the vocabulary of errors and faults, and the `fail_times` budget."""

import pytest

from stuntllm.core.faults import (
    DEFAULT_DELAY_MS,
    ErrorKind,
    Failure,
    FaultBook,
    FaultKind,
    cut_point,
    parse_failure,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("slow", Failure(kind=FaultKind.SLOW)),
        ("CUT", Failure(kind=FaultKind.CUT)),
        ("truncate", Failure(kind=FaultKind.TRUNCATE)),
        ("rate_limit", Failure(kind=ErrorKind.RATE_LIMIT)),
        ("429", Failure(kind=ErrorKind.RATE_LIMIT, status=429)),
        (429, Failure(kind=ErrorKind.RATE_LIMIT, status=429)),
        ("500", Failure(kind=ErrorKind.SERVER_ERROR, status=500)),
        ("503", Failure(kind=ErrorKind.SERVER_ERROR, status=503)),
        ("529", Failure(kind=ErrorKind.OVERLOADED, status=529)),
        ("overloaded", Failure(kind=ErrorKind.OVERLOADED)),
        ("400", Failure(kind=ErrorKind.INVALID_REQUEST, status=400)),
        ("content_filter", Failure(kind=ErrorKind.CONTENT_FILTER)),
        ("context_too_long", Failure(kind=ErrorKind.CONTEXT_TOO_LONG)),
        ("usage_limit", Failure(kind=ErrorKind.USAGE_LIMIT)),
        ("usage_not_included", Failure(kind=ErrorKind.USAGE_NOT_INCLUDED)),
    ],
)
def test_parse_failure_accepts_kinds_and_statuses(value: object, expected: Failure | None) -> None:
    assert parse_failure(value) == expected


def test_parse_failure_passes_a_failure_through() -> None:
    failure = Failure(kind=FaultKind.SLOW)
    assert parse_failure(failure) is failure


@pytest.mark.parametrize("value", ["teapot", "404", "599.0", "600", "1e3", True, ["500"], 500.0])
def test_parse_failure_rejects_anything_else(value: object) -> None:
    with pytest.raises(ValueError, match="fault must be one of"):
        parse_failure(value)


def test_failure_spelling_is_what_the_test_wrote() -> None:
    assert parse_failure("429").spelling == "429"  # type: ignore[union-attr]
    assert parse_failure("rate_limit").spelling == "rate_limit"  # type: ignore[union-attr]
    assert parse_failure("502").spelling == "502"  # type: ignore[union-attr]


def test_every_fault_kind_has_a_default_delay() -> None:
    assert set(DEFAULT_DELAY_MS) == set(FaultKind)
    assert DEFAULT_DELAY_MS[FaultKind.HANG] == 30_000
    assert DEFAULT_DELAY_MS[FaultKind.SLOW] == 1000


def test_fault_book_fails_only_the_first_requests_of_a_tag() -> None:
    book = FaultBook()
    failure = Failure(kind=ErrorKind.SERVER_ERROR, status=500)
    first = [book.should_fail(failure, label="a", fail_times=2, tag="t") for _ in range(3)]
    assert first == [failure, failure, None]
    # another tag has its own budget
    assert book.should_fail(failure, label="a", fail_times=2, tag="other") == failure


def test_fault_book_scopes_a_failure_to_the_labels_listed() -> None:
    book = FaultBook()
    failure = Failure(kind=ErrorKind.RATE_LIMIT, status=429)
    assert book.should_fail(failure, label="dep-1", fail_on=["dep-1"]) == failure
    assert book.should_fail(failure, label="dep-2", fail_on=["dep-1"]) is None
    # a request outside fail_on does not spend one of fail_times
    assert book.should_fail(failure, label="dep-2", fail_on=["dep-1"], fail_times=1) is None
    assert book.should_fail(failure, label="dep-1", fail_on=["dep-1"], fail_times=1) == failure


def test_fault_book_without_a_failure_or_budget() -> None:
    book = FaultBook()
    assert book.should_fail(None, label="a", fail_times=1) is None
    failure = Failure(kind=FaultKind.SLOW)
    assert [book.should_fail(failure, label="a")] * 3 == [failure] * 3


def test_fault_book_reset_restocks_the_budget() -> None:
    book = FaultBook()
    failure = Failure(kind=FaultKind.RESET)
    assert book.should_fail(failure, label="a", fail_times=1, tag="t") == failure
    assert book.should_fail(failure, label="a", fail_times=1, tag="t") is None
    book.reset()
    assert book.should_fail(failure, label="a", fail_times=1, tag="t") == failure


def test_cut_point_keeps_at_least_two_events_and_at_most_half() -> None:
    assert [cut_point(n) for n in range(12)] == [2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 5, 5]
