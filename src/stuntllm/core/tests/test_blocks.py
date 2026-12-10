"""core.plan: the reply's blocks in the order the test chooses."""

import pytest

from stuntllm.core.directives import Channel, DirectiveError, parse_directive
from stuntllm.core.faults import ErrorKind, Failure
from stuntllm.core.plan import (
    ImageBlock,
    ReasoningRequest,
    RequestDescription,
    ResponsePlan,
    ThinkingBlock,
    ToolCallBlock,
    build_plan,
)
from stuntllm.core.usage import Usage

CALL = {"type": "tool_call", "name": "get_weather", "input": {"city": "Paris"}}
ORDER = [
    {"type": "text", "text": "Let me look."},
    CALL,
    {"type": "text", "text": "It is 18C."},
    {"type": "thinking", "text": "the weather first"},
]


def kinds(plan: ResponsePlan) -> list[str]:
    return [block.type for block in plan.blocks]


def request(**fields: object) -> RequestDescription:
    return RequestDescription(protocol="test", **fields)  # type: ignore[arg-type]


def test_blocks_come_in_the_order_the_test_lists_them() -> None:
    directive = parse_directive({"blocks": ORDER})
    plan = build_plan(directive, request())
    assert kinds(plan) == ["text", "tool_call", "text"]
    assert plan.blocks[0].text == "Let me look."
    assert plan.blocks[2].text == "It is 18C."
    assert plan.stop == "tool_calls"


def test_a_thinking_block_keeps_its_place_when_the_request_enabled_thinking() -> None:
    directive = parse_directive({"blocks": ORDER})
    plan = build_plan(directive, request(reasoning=ReasoningRequest(enabled=True)))
    assert kinds(plan) == ["text", "tool_call", "text", "thinking"]
    assert isinstance(plan.blocks[3], ThinkingBlock)
    assert plan.blocks[3].text == "the weather first"


def test_a_thinking_block_is_left_out_when_the_request_did_not_enable_thinking() -> None:
    """The rule of the shorthand holds for a listed block too: no reasoning is answered
    unless the request turned the thinking on."""
    directive = parse_directive({"blocks": [{"type": "thinking", "text": "hm"}]})
    assert build_plan(directive, request()).blocks == ()


def test_blocks_replace_the_shorthand_so_no_default_text_is_added() -> None:
    directive = parse_directive({"blocks": [CALL]})
    plan = build_plan(directive, request())
    (call,) = plan.blocks
    assert isinstance(call, ToolCallBlock)
    assert (call.name, call.input) == ("get_weather", {"city": "Paris"})
    assert plan.usage == Usage(input_tokens=10, output_tokens=5)


def test_several_calls_and_text_between_them() -> None:
    directive = parse_directive(
        {
            "blocks": [
                CALL,
                {"type": "text", "text": "and"},
                {"type": "tool_call", "name": "get_time", "input": {}},
            ]
        }
    )
    plan = build_plan(directive, request())
    assert kinds(plan) == ["tool_call", "text", "tool_call"]
    ids = [block.id for block in plan.blocks if isinstance(block, ToolCallBlock)]
    assert len(set(ids)) == 2


def test_a_listed_text_block_without_text_is_left_out() -> None:
    directive = parse_directive({"blocks": [{"type": "text", "text": ""}]})
    assert build_plan(directive, request()).blocks == ()
    assert build_plan(directive, request()).stop == "end_turn"


def test_only_blocks_ends_the_turn_unless_one_is_a_call() -> None:
    text = {"blocks": [{"type": "text", "text": "done"}]}
    assert build_plan(parse_directive(text), request()).stop == "end_turn"


def test_blocks_survive_an_error_and_a_content_filter_like_the_shorthand() -> None:
    directive = parse_directive({"blocks": ORDER})
    failed = build_plan(directive, request(), failure=Failure(kind=ErrorKind.RATE_LIMIT))
    assert (failed.blocks, failed.error) == ((), ErrorKind.RATE_LIMIT)
    filtered = build_plan(directive, request(), failure=Failure(kind=ErrorKind.CONTENT_FILTER))
    assert (filtered.blocks, filtered.stop) == ((), "content_filter")


@pytest.mark.parametrize("shorthand", ["text", "thinking", "tool_calls"])
def test_blocks_cannot_be_combined_with_the_keys_they_replace(shorthand: str) -> None:
    value: object = [] if shorthand == "tool_calls" else "written by the test"
    directive: dict[str, object] = {"blocks": [CALL], shorthand: value}
    with pytest.raises(DirectiveError) as caught:
        parse_directive(directive, Channel.BODY)
    assert shorthand in caught.value.problem
    assert "blocks cannot be combined with" in caught.value.problem


def test_blocks_and_a_default_text_are_not_a_combination() -> None:
    """Only a key the test wrote counts: `text` has a default, and `blocks` replaces it."""
    assert build_plan(parse_directive({"blocks": [CALL]}), request()).blocks[0].type == (
        "tool_call"
    )


@pytest.mark.parametrize(
    "block",
    [
        {"type": "binary"},
        {"type": "image", "text": "a picture carries no text"},
        {"type": "text"},
        {"type": "tool_call", "name": "f", "input": []},
        {"type": "thinking", "text": 1},
    ],
)
def test_a_block_that_cannot_be_read_is_refused(block: dict[str, object]) -> None:
    with pytest.raises(DirectiveError):
        parse_directive({"blocks": [block]}, Channel.BODY)


def test_the_log_keeps_the_blocks_as_the_test_wrote_them() -> None:
    directive = parse_directive({"blocks": ORDER})
    assert directive.to_json()["blocks"] == ORDER
    assert parse_directive({}).to_json()["blocks"] == []


def test_an_image_block_keeps_its_place_and_does_not_end_the_turn_like_a_call() -> None:
    """A picture is one of the reply's blocks: it takes no text, and only a codec that can
    carry it sends it."""
    directive = parse_directive({"blocks": [{"type": "image"}, {"type": "text", "text": "here"}]})
    plan = build_plan(directive, request())
    assert kinds(plan) == ["image", "text"]
    assert isinstance(plan.blocks[0], ImageBlock)
    assert plan.blocks[0].id
    assert plan.stop == "end_turn"
    (only,) = build_plan(parse_directive({"blocks": [{"type": "image"}]}), request()).blocks
    assert isinstance(only, ImageBlock)
    assert only.id != plan.blocks[0].id, "each picture has an id of its own"
    assert directive.to_json()["blocks"] == [{"type": "image"}, {"type": "text", "text": "here"}]


def test_an_image_block_is_dropped_with_the_other_blocks_by_an_error_or_a_filter() -> None:
    directive = parse_directive({"blocks": [{"type": "image"}]})
    failed = build_plan(directive, request(), failure=Failure(kind=ErrorKind.RATE_LIMIT))
    filtered = build_plan(directive, request(), failure=Failure(kind=ErrorKind.CONTENT_FILTER))
    assert (failed.blocks, filtered.blocks) == ((), ())


def test_a_plan_reads_its_blocks_back_from_json() -> None:
    plan = ResponsePlan.model_validate(
        {
            "request": {"protocol": "test"},
            "directive": {"blocks": [CALL]},
            "blocks": [{"type": "tool_call", "id": "1", "name": "f", "input": {}}],
        }
    )
    assert kinds(plan) == ["tool_call"]
