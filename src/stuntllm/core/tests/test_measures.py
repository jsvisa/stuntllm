"""core.usage: what a provider bills without counting tokens."""

import pytest

from stuntllm.core.directives import Channel, DirectiveError, Resolved, parse_directive
from stuntllm.core.plan import RequestDescription, build_plan, counted
from stuntllm.core.recorder import Recorder
from stuntllm.core.usage import Usage

TOKENS = {
    "input_tokens": 10,
    "output_tokens": 5,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}
EVERYTHING = {
    "images": 2,
    "image_tokens": 640,
    "seconds": 2.5,
    "characters": 120,
    "search_units": 3,
}


def test_the_token_counts_are_what_every_text_protocol_reports() -> None:
    usage = Usage(**EVERYTHING, input_tokens=700)  # type: ignore[arg-type]
    assert usage.model_dump() == {**TOKENS, "input_tokens": 700}
    assert Usage().to_json() == TOKENS


def test_to_json_adds_each_measure_that_is_set() -> None:
    usage = Usage(**EVERYTHING)  # type: ignore[arg-type]
    assert usage.to_json() == {**TOKENS, **EVERYTHING}
    assert Usage(images=2).to_json() == {**TOKENS, "images": 2}


def test_a_directive_sets_them_and_the_plan_keeps_them() -> None:
    directive = parse_directive({"images": 2, "search_units": 3, "seconds": 1.5})
    usage = build_plan(directive, RequestDescription(protocol="test")).usage
    assert (usage.images, usage.search_units, usage.seconds, usage.characters) == (2, 3, 1.5, 0)
    assert usage.input_tokens == 10
    assert directive.to_json()["search_units"] == 3


def test_a_count_from_somewhere_else_keeps_the_measures() -> None:
    """The prompt cache gives the token counts; what else is billed still comes from the test."""
    directive = parse_directive({"cache": "auto", "images": 4, "characters": 99})
    usage = counted(directive, 313, 5, 0, 0)
    assert usage.to_json() == {
        **TOKENS,
        "input_tokens": 313,
        "images": 4,
        "characters": 99,
    }


def test_a_fault_costs_what_a_test_says_it_does() -> None:
    directive = parse_directive({"images": 2})
    assert build_plan(directive, RequestDescription(protocol="test")).usage.images == 2


@pytest.mark.parametrize(
    "raw",
    [
        {"images": -1},
        {"image_tokens": "6"},
        {"image_tokens": 640, "input": 100},
        {"images": "2"},
        {"images": 1.5},
        {"search_units": True},
        {"seconds": "5"},
        {"seconds": -0.5},
    ],
)
def test_a_measure_that_cannot_be_read_is_refused(raw: dict[str, object]) -> None:
    with pytest.raises(DirectiveError):
        parse_directive(raw, Channel.BODY)


def test_seconds_take_a_whole_number_or_a_fraction() -> None:
    assert parse_directive({"seconds": 30}).seconds == 30.0
    assert parse_directive({"seconds": 2.98}).seconds == 2.98


def test_the_request_log_keeps_the_measures_that_are_set() -> None:
    recorder = Recorder()
    directive = parse_directive({"images": 2, "seconds": 2.5})
    usage = build_plan(directive, RequestDescription(protocol="test")).usage
    arrival = recorder.start(method="POST", path="/", label="", protocol="", headers=[], body=b"")
    recorder.finish(
        arrival,
        model="",
        stream=False,
        resolved=Resolved(directive, Channel.BODY),
        status=200,
        usage=usage,
    )
    entry = recorder.entries()[0]
    assert entry["usage"] == {**TOKENS, "images": 2, "seconds": 2.5}
    assert entry["directive"]["images"] == 2


def test_image_tokens_are_the_image_part_of_the_input() -> None:
    directive = parse_directive({"input": 700, "image_tokens": 640})
    usage = build_plan(directive, RequestDescription(protocol="test")).usage
    assert (usage.input_tokens, usage.image_tokens) == (700, 640)
    assert usage.to_json() == {**TOKENS, "input_tokens": 700, "image_tokens": 640}
