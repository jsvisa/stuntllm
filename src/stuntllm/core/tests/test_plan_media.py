"""core.plan: an answer that stands for seconds of media is metered in them, not in tokens."""

from stuntllm.core.directives import Directive, parse_directive
from stuntllm.core.plan import RequestDescription, build_plan
from stuntllm.core.usage import MediaUsage, Usage


def request(**fields: object) -> RequestDescription:
    return RequestDescription(protocol="test", **fields)  # type: ignore[arg-type]


def test_an_answer_that_stands_for_seconds_is_metered_in_them() -> None:
    plan = build_plan(parse_directive({"input": 100, "output": 20}), request(seconds=8))
    assert plan.usage == MediaUsage(seconds=8)
    assert plan.usage.model_dump() == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "seconds": 8,
    }


def test_any_other_answer_is_counted_in_tokens_as_before() -> None:
    assert build_plan(Directive(), request()).usage == Usage()
    assert build_plan(parse_directive({"input": 100}), request()).usage.input_tokens == 100
    # The usage a token answer reports is unchanged by what phase 3 added.
    assert Usage().model_dump() == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }


def test_a_description_says_whether_its_answer_carries_tokens() -> None:
    assert request().carries_tokens is True
    assert request(carries_tokens=False, seconds=8).carries_tokens is False
