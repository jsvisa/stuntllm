"""core.plan: a directive becomes the same plan whatever the protocol."""

import pytest
from pydantic import ValidationError

from stuntllm.core.directives import Channel, Directive, parse_directive
from stuntllm.core.faults import ErrorKind, Failure, Fault, FaultKind
from stuntllm.core.plan import (
    ReasoningRequest,
    RequestDescription,
    ResponsePlan,
    ThinkingBlock,
    ToolCallBlock,
    build_plan,
    pieces,
    token_hex,
)
from stuntllm.core.rate_limits import Window
from stuntllm.core.usage import Usage

CALL_INPUT = {"city": "Paris", "days": 3}
TOOLS = {
    "tool_calls": [{"name": "get_weather", "input": CALL_INPUT}],
    "text": "calling",
}


def request(**fields: object) -> RequestDescription:
    return RequestDescription(protocol="test", **fields)  # type: ignore[arg-type]


def block_types(plan: ResponsePlan) -> list[str]:
    return [block.type for block in plan.blocks]


def test_the_default_directive_is_a_fixed_default_plan() -> None:
    plan = build_plan(Directive(), request())
    assert [block.type for block in plan.blocks] == ["text"]
    assert plan.blocks[0].text == "ok"
    assert plan.usage == Usage(input_tokens=10, output_tokens=5)
    assert plan.stop == "end_turn"
    assert (plan.channel, plan.error, plan.fault) == (None, None, None)


def test_blocks_come_in_order_thinking_text_tool_calls() -> None:
    directive = parse_directive({**TOOLS, "thinking": "first the weather"})
    plan = build_plan(directive, request(reasoning=ReasoningRequest(enabled=True)))
    assert block_types(plan) == ["thinking", "text", "tool_call"]
    assert isinstance(plan.blocks[0], ThinkingBlock)
    assert plan.blocks[0].text == "first the weather"
    assert plan.blocks[0].id
    call = plan.blocks[2]
    assert isinstance(call, ToolCallBlock)
    assert (call.name, call.input) == ("get_weather", CALL_INPUT)


def test_thinking_is_answered_only_when_the_request_enabled_it() -> None:
    directive = parse_directive({**TOOLS, "thinking": "first the weather"})
    assert block_types(build_plan(directive, request())) == ["text", "tool_call"]


def test_an_empty_text_makes_a_reply_without_text() -> None:
    plan = build_plan(parse_directive({"text": ""}), request())
    assert plan.blocks == ()
    assert plan.stop == "end_turn"


def test_tool_calls_set_the_stop_reason_and_carry_their_arguments() -> None:
    plan = build_plan(parse_directive({**TOOLS, "text": ""}), request())
    (call,) = plan.blocks
    assert isinstance(call, ToolCallBlock)
    assert plan.stop == "tool_calls"
    assert call.arguments == '{"city":"Paris","days":3}'


def test_every_plan_has_fresh_ids_and_a_creation_time() -> None:
    first = build_plan(Directive(), request(), now=7)
    second = build_plan(Directive(), request(), now=7)
    assert first.id != second.id
    assert first.created_at == 7
    assert len(token_hex()) == 32


def test_usage_comes_from_the_directive() -> None:
    directive = parse_directive(
        {"input": 1000, "output": 200, "cache_read": 300, "cache_write": 400, "reasoning": 50}
    )
    usage = build_plan(directive, request()).usage
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 200
    assert usage.cache_read_tokens == 300
    assert usage.cache_write_tokens == 400
    assert usage.reasoning_tokens == 50


def test_usage_may_come_from_somewhere_else() -> None:
    counted = Usage(input_tokens=313, output_tokens=5)
    plan = build_plan(Directive(input=10), request(), usage=counted)
    assert plan.usage is counted


def test_iterations_are_summed_into_the_usage() -> None:
    directive = parse_directive(
        {
            "iterations": [
                {"type": "message", "input": 10, "output": 1},
                {"type": "message", "input": 5, "output": 2},
            ]
        }
    )
    usage = build_plan(directive, request()).usage
    assert (usage.input_tokens, usage.output_tokens) == (15, 3)


def test_a_plan_can_be_built_for_a_given_channel() -> None:
    plan = build_plan(Directive(), request(), channel=Channel.HEADER)
    assert plan.channel is Channel.HEADER


# --- errors ---


@pytest.mark.parametrize(
    ("failure", "kind"),
    [
        (Failure(kind=ErrorKind.RATE_LIMIT, status=429), "rate_limit"),
        (Failure(kind=ErrorKind.CONTEXT_TOO_LONG), "context_too_long"),
        (Failure(kind=ErrorKind.OVERLOADED, status=529), "overloaded"),
        (Failure(kind=ErrorKind.SERVER_ERROR, status=500), "server_error"),
    ],
)
def test_an_error_replaces_the_blocks(failure: Failure, kind: str) -> None:
    plan = build_plan(parse_directive({**TOOLS, "fault": "500"}), request(), failure=failure)
    assert plan.error == kind
    assert (plan.blocks, plan.fault) == ((), None)


def test_the_status_a_test_named_is_kept() -> None:
    named = Failure(kind=ErrorKind.SERVER_ERROR, status=503)
    plan = build_plan(Directive(), request(), failure=named)
    assert (plan.error, plan.error_status) == ("server_error", 503)
    bare = build_plan(Directive(), request(), failure=Failure(kind=ErrorKind.SERVER_ERROR))
    assert bare.error_status is None


def test_a_content_filter_is_a_filtered_answer_not_an_http_error() -> None:
    filtered = Failure(kind=ErrorKind.CONTENT_FILTER)
    plan = build_plan(parse_directive(TOOLS), request(), failure=filtered)
    assert plan.error is None
    assert (plan.blocks, plan.stop) == ((), "content_filter")


# --- subscription limits ---


NOW = 1_700_000_000


def test_a_usage_limit_without_answers_is_the_plain_rate_limit() -> None:
    plan = build_plan(parse_directive({"fault": "usage_limit"}), request())
    assert plan.error is ErrorKind.RATE_LIMIT


def test_a_usage_limit_a_protocol_answers_stays_one() -> None:
    plan = build_plan(
        parse_directive({"fault": "usage_limit"}),
        request(),
        now=NOW,
        answers={ErrorKind.USAGE_LIMIT},
    )
    assert plan.error is ErrorKind.USAGE_LIMIT
    assert plan.rate_limits.five_hour == Window(utilization=1.0, reset=NOW + 3600)


def test_the_window_a_directive_names_is_the_one_filled() -> None:
    plan = build_plan(
        parse_directive({"fault": "usage_limit", "window": "seven_day"}),
        request(),
        now=NOW,
        answers={ErrorKind.USAGE_LIMIT},
    )
    assert plan.rate_limits.seven_day == Window(utilization=1.0, reset=NOW + 3600)
    assert plan.rate_limits.five_hour is None


def test_a_window_the_test_set_is_kept_as_set() -> None:
    directive = parse_directive(
        {"fault": "usage_limit", "rate_limits": {"five_hour": {"utilization": 0.8}}}
    )
    plan = build_plan(directive, request(), now=NOW, answers={ErrorKind.USAGE_LIMIT})
    assert plan.rate_limits.five_hour == Window(utilization=0.8, reset=None)


def test_usage_not_included_answers_and_fills_nothing() -> None:
    with_answers = build_plan(
        parse_directive({"fault": "usage_not_included"}),
        request(),
        now=NOW,
        answers={ErrorKind.USAGE_LIMIT, ErrorKind.USAGE_NOT_INCLUDED},
    )
    assert with_answers.error is ErrorKind.USAGE_NOT_INCLUDED
    assert with_answers.rate_limits.to_json() == {}
    without = build_plan(parse_directive({"fault": "usage_not_included"}), request())
    assert without.error is ErrorKind.RATE_LIMIT


def test_a_rate_limit_with_a_window_fills_nothing() -> None:
    plan = build_plan(
        parse_directive({"fault": "429", "window": "seven_day"}),
        request(),
        now=NOW,
        answers={ErrorKind.USAGE_LIMIT},
    )
    assert plan.error is ErrorKind.RATE_LIMIT
    assert plan.rate_limits.to_json() == {}


# --- faults ---


def test_a_fault_gets_its_delay_from_the_directive_or_the_default() -> None:
    slow = parse_directive({"fault": "slow", "delay_ms": 5})
    assert build_plan(slow, request()).fault == Fault(kind=FaultKind.SLOW, delay_ms=5)
    hang = parse_directive({"fault": "hang"})
    assert build_plan(hang, request()).fault == Fault(kind=FaultKind.HANG, delay_ms=30_000)
    cut = parse_directive({"fault": "cut"})
    assert build_plan(cut, request()).fault == Fault(kind=FaultKind.CUT, delay_ms=0)


def test_midstream_is_a_500_unless_the_request_streams() -> None:
    directive = parse_directive({"fault": "midstream"})
    plain = build_plan(directive, request())
    assert (plain.error, plain.fault) == ("server_error", None)
    streamed = build_plan(directive, request(stream=True))
    assert streamed.error is None
    assert streamed.fault == Fault(kind=FaultKind.MIDSTREAM, delay_ms=0)


def test_a_fault_the_budget_spared_leaves_the_plan_intact() -> None:
    directive = parse_directive({"fault": "500", "fail_times": 1})
    plan = build_plan(directive, request(), failure=None)
    assert (plan.error, plan.fault) == (None, None)
    assert block_types(plan) == ["text"]


def test_a_plan_is_immutable() -> None:
    plan = build_plan(Directive(), request())
    with pytest.raises(ValidationError):
        plan.stop = "tool_calls"  # type: ignore[misc]


def test_pieces_cut_text_into_stream_deltas() -> None:
    assert pieces("abcdefghijkl") == ["abcd", "efgh", "ijkl"]
    assert pieces("abc") == ["abc"]
    assert pieces("") == []


def test_a_plan_reads_its_blocks_back_from_json() -> None:
    plan = ResponsePlan.model_validate(
        {
            "request": {"protocol": "test"},
            "directive": {"text": "hi"},
            "blocks": [
                {"type": "text", "text": "hi"},
                {"type": "tool_call", "id": "1", "name": "f", "input": {}},
            ],
        }
    )
    assert block_types(plan) == ["text", "tool_call"]


def test_a_stop_key_says_why_the_answer_ended_and_leaves_its_content_alone() -> None:
    plan = build_plan(parse_directive({"text": "abc", "stop": "max_tokens"}), request())
    assert plan.stop == "max_tokens"
    assert [block.text for block in plan.blocks if block.type == "text"] == ["abc"]
    calls = build_plan(parse_directive({**TOOLS, "stop": "max_tokens"}), request())
    assert (calls.stop, block_types(calls)) == ("max_tokens", ["text", "tool_call"])


def test_a_content_filter_wins_over_the_stop_key_and_an_error_has_no_answer_to_stop() -> None:
    directive = parse_directive({"stop": "max_tokens"})
    filtered = build_plan(directive, request(), failure=Failure(kind=ErrorKind.CONTENT_FILTER))
    assert (filtered.stop, filtered.blocks) == ("content_filter", ())
    failed = build_plan(directive, request(), failure=Failure(kind=ErrorKind.RATE_LIMIT))
    assert (failed.error, failed.blocks) == (ErrorKind.RATE_LIMIT, ())


def test_an_unknown_stop_is_refused() -> None:
    with pytest.raises(ValueError, match="stop"):
        parse_directive({"stop": "end_turn"})
