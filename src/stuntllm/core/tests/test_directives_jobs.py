"""core.directives: the keys that move asynchronous work."""

import pytest

from stuntllm.core.directives import (
    Directive,
    DirectiveError,
    parse_directive,
    parse_directive_text,
)


def test_every_job_key_is_optional() -> None:
    directive = Directive()
    assert (directive.job, directive.polls, directive.pending_ms, directive.job_error) == (
        None,
        None,
        None,
        "",
    )


def test_the_job_keys_are_read_from_any_channel() -> None:
    directive = parse_directive({"job": "fail", "polls": 2, "pending_ms": 50, "job_error": "no"})
    assert (directive.job, directive.polls, directive.pending_ms, directive.job_error) == (
        "fail",
        2,
        50,
        "no",
    )
    assert (
        parse_directive_text(
            "job=pending; polls=3",
            __import__("stuntllm.core.directives", fromlist=["Channel"]).Channel.HEADER,
        ).polls
        == 3
    )


@pytest.mark.parametrize("step", ["complete", "fail", "expire", "pending"])
def test_the_steps_a_job_may_take(step: str) -> None:
    assert parse_directive({"job": step}).job == step


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ({"job": "delete"}, "job"),
        ({"job": 4}, "job"),
        ({"polls": -1}, "polls"),
        ({"polls": "3"}, "polls"),
        ({"pending_ms": 1.5}, "pending_ms"),
        ({"job_error": ["no"]}, "job_error"),
    ],
)
def test_a_bad_value_names_its_key(raw: dict[str, object], key: str) -> None:
    with pytest.raises(DirectiveError, match=key):
        parse_directive(raw)


def test_the_log_keeps_the_job_keys() -> None:
    as_json = parse_directive({"job": "pending", "polls": 3}).to_json()
    assert (as_json["job"], as_json["polls"], as_json["pending_ms"], as_json["job_error"]) == (
        "pending",
        3,
        None,
        "",
    )
