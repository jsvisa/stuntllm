"""core.directives: reading a directive from the three channels."""

import json

import pytest

from stuntllm.core.directives import (
    Channel,
    Directive,
    DirectiveError,
    ToolCall,
    iteration_usage,
    markers_in,
    parse_defaults,
    parse_directive,
    parse_directive_text,
    resolve_directive,
    strings_of,
    without_markers,
)
from stuntllm.core.faults import ErrorKind, Failure, FaultKind

ASK = {"input": 1000, "output": 200, "cache_read": 300, "cache_write": 400, "reasoning": 50}
PROMPT = f"hello [[stuntllm:{json.dumps(ASK)}]]"
TURN = [{"type": "text", "text": PROMPT}]
URL_DIRECTIVE = "stuntllm=input=10;fault=500"
ASK_JSON = json.dumps(ASK)


# --- one directive ---


def test_the_default_directive_is_the_fixed_default_answer() -> None:
    directive = Directive()
    assert directive == Directive(input=10, output=5, text="ok")
    assert (directive.cache_read, directive.cache_write, directive.reasoning) == (0, 0, 0)
    assert (directive.fault, directive.tool_calls, directive.thinking, directive.tag) == (
        None,
        (),
        "",
        "",
    )
    assert directive.to_json()["text"] == "ok"


def test_every_key_of_the_directive() -> None:
    directive = parse_directive(
        {
            **ASK,
            "cache": "auto",
            "text": "calling",
            "thinking": "first the weather",
            "tool_calls": [{"name": "get_weather", "input": {"city": "Paris"}}],
            "fault": "500",
            "retry_after": 7,
            "delay_ms": 250,
            "fail_on": ["dep-1"],
            "fail_times": 2,
            "tag": "case-7",
            "iterations": [
                {"type": "message", "input": 1},
                {"type": "advisor_message", "input": 5},
            ],
        }
    )
    assert directive.input == 1000
    assert directive.reasoning == 50
    assert directive.cache == "auto"
    assert directive.tool_calls == (ToolCall(name="get_weather", input={"city": "Paris"}),)
    assert directive.fault == Failure(kind=ErrorKind.SERVER_ERROR, status=500)
    assert (directive.retry_after, directive.delay_ms) == (7, 250)
    assert (directive.fail_on, directive.fail_times, directive.tag) == (("dep-1",), 2, "case-7")


def test_a_tool_call_without_input_takes_an_empty_object() -> None:
    directive = parse_directive({"tool_calls": [{"name": "ping"}]})
    assert directive.tool_calls[0].input == {}


@pytest.mark.parametrize(
    "raw",
    [
        {"input": -1},
        {"input": "5"},
        {"input": 1.5},
        {"input": True},
        {"fault": "teapot"},
        {"fault": "404"},
        {"fail_on": "dep"},
        {"fail_on": [1]},
        {"fail_times": -1},
        {"cache": "yes"},
        {"cache_write": None},
        {"unknown": 1},
        {"tool_calls": [{"name": 1}]},
        {"tool_calls": [{"name": "f", "input": []}]},
        {"tool_calls": [{"input": {}}]},
        {"iterations": [{"type": "other"}]},
        {"retry_after": "soon"},
    ],
)
def test_a_bad_value_is_refused(raw: object) -> None:
    with pytest.raises(DirectiveError):
        parse_directive(raw, Channel.BODY)


def test_a_directive_must_be_an_object() -> None:
    with pytest.raises(DirectiveError, match="must be a JSON object"):
        parse_directive([1, 2], Channel.BODY)


def test_the_error_names_the_problem_and_the_channel() -> None:
    with pytest.raises(DirectiveError) as caught:
        parse_directive({"input": -1}, Channel.URL)
    assert caught.value.channel is Channel.URL
    assert "input" in caught.value.problem
    assert "url channel" in str(caught.value)


# --- the marker ---


def test_a_marker_may_contain_the_marker_end_inside_a_string() -> None:
    text = 'before [[stuntllm:{"text": "a}]]b"}]] after'
    assert markers_in(text) == ['{"text": "a}]]b"}']
    assert parse_directive_text(markers_in(text)[0], Channel.BODY).text == "a}]]b"


def test_every_marker_in_a_text_in_order() -> None:
    text = '[[stuntllm:{"input": 1}]] and [[stuntllm:input=2]] and [[stuntllm:{}]]'
    assert markers_in(text) == ['{"input": 1}', "input=2", "{}"]


def test_a_text_loses_its_markers_and_keeps_the_rest() -> None:
    text = 'before [[stuntllm:{"text": "a}]]b"}]] and [[stuntllm:input=2]] and [[stuntllm:{}]]'
    assert without_markers(text) == "before  and  and "
    assert without_markers("no marker") == "no marker"
    assert without_markers("[[stuntllm:input=8") == ""


def test_strings_of_walks_a_json_value_depth_first() -> None:
    value = {"a": ["one", {"b": "two"}], "c": {"d": ("three", 4)}}
    assert list(strings_of(value)) == ["one", "two", "three"]


def test_an_unterminated_marker_is_read_to_the_end_of_the_text() -> None:
    assert parse_directive_text(markers_in("[[stuntllm:input=8")[0], Channel.BODY).input == 8


@pytest.mark.parametrize("text", ["not json", '{"input": }', "[1, 2]", "input", "input=1; nope"])
def test_a_marker_that_cannot_be_read_is_an_error(text: str) -> None:
    with pytest.raises(DirectiveError):
        parse_directive_text(text, Channel.BODY)


def test_an_empty_marker_is_the_default_answer_on_the_body_channel() -> None:
    resolved = resolve_directive(body=[["[[stuntllm:]]"]])
    assert resolved.directive == Directive()
    assert resolved.channel is Channel.BODY


# --- channel 1: the body ---


def test_body_marker_in_the_last_user_turn() -> None:
    resolved = resolve_directive(body=[TURN])
    assert resolved.channel is Channel.BODY
    assert resolved.directive.input == ASK["input"]
    assert resolved.directive.reasoning == ASK["reasoning"]


def test_the_last_marker_in_the_turn_wins() -> None:
    resolved = resolve_directive(body=[['[[stuntllm:{"input": 1}]]', '[[stuntllm:{"input": 2}]]']])
    assert resolved.directive.input == 2


def test_the_last_user_turn_wins_over_metadata() -> None:
    resolved = resolve_directive(body=[['[[stuntllm:{"input": 1}]]'], {"case": PROMPT}])
    assert resolved.directive.input == 1


def test_metadata_is_used_when_the_turn_has_no_marker() -> None:
    resolved = resolve_directive(body=[["no marker here"], {"case": PROMPT}])
    assert resolved.directive.input == ASK["input"]
    assert resolved.channel is Channel.BODY


def test_a_marker_in_an_earlier_place_is_not_looked_for() -> None:
    """Only the places a codec lists are searched: an earlier turn's marker does not apply."""
    resolved = resolve_directive(body=[["the last turn"]])
    assert resolved.directive == Directive()
    assert resolved.channel is None


# --- channel 2: the URL ---


def test_path_segment_and_query_parameter() -> None:
    resolved = resolve_directive(path=["d", "dep-a", URL_DIRECTIVE])
    assert resolved.channel is Channel.URL
    assert (resolved.directive.input, resolved.directive.fault) == (
        10,
        Failure(kind=ErrorKind.SERVER_ERROR, status=500),
    )
    resolved = resolve_directive(
        query=[("api-version", "2025-04-01-preview"), ("stuntllm", ASK_JSON)]
    )
    assert resolved.directive.cache_write == ASK["cache_write"]


def test_path_and_query_merge_and_the_query_wins_per_key() -> None:
    resolved = resolve_directive(
        path=["stuntllm=input=1;output=20"], query=[("stuntllm", "input=2")]
    )
    assert (resolved.directive.input, resolved.directive.output) == (2, 20)


def test_a_label_segment_that_only_starts_like_a_directive_is_a_label() -> None:
    resolved = resolve_directive(path=["stuntllm", "stuntllmish=1", "stuntllmx=y"])
    assert resolved.directive == Directive()
    assert resolved.channel is None


# --- channel 3: the header ---


def test_header() -> None:
    resolved = resolve_directive(
        headers=[("content-type", "application/json"), ("x-stuntllm", "input=3, output=4")]
    )
    assert resolved.channel is Channel.HEADER
    assert (resolved.directive.input, resolved.directive.output) == (3, 4)


def test_several_headers_merge() -> None:
    resolved = resolve_directive(
        headers=[("x-stuntllm", "input=3"), ("x-stuntllm", "output=4;input=5")]
    )
    assert (resolved.directive.input, resolved.directive.output) == (5, 4)


# --- precedence ---


def test_the_first_channel_with_a_directive_wins() -> None:
    every = {
        "body": [TURN],
        "path": ["stuntllm=input=2"],
        "headers": [("x-stuntllm", "input=3")],
    }
    assert resolve_directive(**every).directive.input == ASK["input"]
    assert resolve_directive(**{**every, "body": []}).directive.input == 2
    assert resolve_directive(**{**every, "body": [], "path": []}).directive.input == 3


def test_without_a_directive_the_answer_is_the_default() -> None:
    resolved = resolve_directive(
        path=["dep-a"], query=[("api-version", "1")], headers=[("accept", "*/*")]
    )
    assert resolved.directive == Directive()
    assert resolved.channel is None


# --- the server's defaults ---


def test_defaults_go_under_the_request_s_own_directive_on_every_channel() -> None:
    """A request keeps what it names, and gets the default for what it does not."""
    defaults = parse_defaults({"input": 100, "text": "pong"})
    marker = ['[[stuntllm:{"input": 7}]]']
    for given, channel in (
        ({"body": marker}, Channel.BODY),
        ({"path": ["stuntllm=input=7"]}, Channel.URL),
        ({"query": [("stuntllm", "input=7")]}, Channel.URL),
        ({"headers": [("x-stuntllm", "input=7")]}, Channel.HEADER),
    ):
        resolved = resolve_directive(**given, defaults=defaults)
        assert (resolved.directive.input, resolved.directive.text) == (7, "pong")
        assert resolved.channel is channel


def test_a_request_with_no_directive_gets_every_default() -> None:
    resolved = resolve_directive(
        path=["dep-a"], defaults=parse_defaults({"input": 100, "text": "pong"})
    )
    assert resolved.directive == Directive(input=100, text="pong")
    assert resolved.channel is Channel.DEFAULTS


def test_no_defaults_and_an_empty_table_are_the_fixed_default() -> None:
    assert resolve_directive().channel is None
    resolved = resolve_directive(defaults={})
    assert (resolved.directive, resolved.channel) == (Directive(), None)


def test_defaults_are_checked_where_they_are_given() -> None:
    assert parse_defaults({"input": 100}) == {"input": 100}
    for bad in ({"nope": 1}, {"input": "many"}, ["input"]):
        with pytest.raises(DirectiveError, match="defaults channel") as raised:
            parse_defaults(bad)
        assert raised.value.channel is Channel.DEFAULTS
    with pytest.raises(DirectiveError, match=r"defaults channel\): nope: "):
        parse_defaults({"nope": 1})


def test_a_bad_directive_on_a_later_channel_is_not_reached() -> None:
    """The body's directive is used, so a broken one in the header is never read."""
    resolved = resolve_directive(
        body=[['[[stuntllm:{"input": 1}]]']], headers=[("x-stuntllm", "nope")]
    )
    assert resolved.directive.input == 1


# --- the key=value list ---


def test_a_list_reads_scalars_and_json() -> None:
    directive = parse_directive_text(
        'input=10; text="a,b;c"; thinking=none; tool_calls=[{"name":"f","input":{"x":[1,2]}}];'
        ' fail_on=["a","b"]; cache=auto; delay_ms=0',
        Channel.HEADER,
    )
    assert directive.input == 10
    assert directive.text == "a,b;c"
    assert directive.thinking == "none"
    assert directive.tool_calls == (ToolCall(name="f", input={"x": [1, 2]}),)
    assert directive.fail_on == ("a", "b")
    assert (directive.cache, directive.delay_ms) == ("auto", 0)


def test_a_list_value_may_be_json_object_shaped() -> None:
    directive = parse_directive_text('tool_calls=[{"name":"f","input":{"a":1,"b":2}}]', Channel.URL)
    assert directive.tool_calls[0].input == {"a": 1, "b": 2}


def test_a_json_object_is_read_as_json_anywhere_outside_a_marker() -> None:
    directive = parse_directive_text('{"fault": "429", "retry_after": 7}', Channel.HEADER)
    assert directive.fault == Failure(kind=ErrorKind.RATE_LIMIT, status=429)
    assert directive.retry_after == 7


@pytest.mark.parametrize("text", ["input", "=5", "input=1;nope", "input=[1,"])
def test_a_list_that_cannot_be_read_is_an_error(text: str) -> None:
    with pytest.raises(DirectiveError):
        parse_directive_text(text, Channel.URL)


# --- faults and iterations ---


def test_the_subscription_keys_parse_from_json_and_a_list() -> None:
    directive = parse_directive(
        {"fault": "usage_limit", "window": "seven_day", "plan": "pro"}, Channel.BODY
    )
    assert (directive.window, directive.plan) == ("seven_day", "pro")
    from_list = parse_directive_text("fault=usage_limit, window=seven_day, plan=pro", Channel.URL)
    assert (from_list.window, from_list.plan) == ("seven_day", "pro")


@pytest.mark.parametrize(
    "raw",
    [
        {"fault": "usage_limit", "window": "month"},
        {"fault": "usage_limit", "plan": "ultimate"},
        {"window": "seven_day", "plan": "not-a-plan"},
    ],
)
def test_a_bad_subscription_value_is_refused(raw: object) -> None:
    with pytest.raises(DirectiveError):
        parse_directive(raw, Channel.BODY)


def test_the_subscription_keys_are_kept_by_to_json() -> None:
    directive = parse_directive({"fault": "usage_limit", "window": "five_hour", "plan": "team"})
    as_json = directive.to_json()
    assert (as_json["window"], as_json["plan"]) == ("five_hour", "team")
    assert parse_directive({}).to_json()["window"] is None
    assert parse_directive({}).to_json()["plan"] is None


def test_the_subscription_keys_are_accepted_with_any_other_fault() -> None:
    directive = parse_directive({"fault": "slow", "window": "seven_day", "plan": "plus"})
    assert directive.fault == Failure(kind=FaultKind.SLOW)
    assert (directive.window, directive.plan) == ("seven_day", "plus")


def test_fault_values_keep_their_spelling() -> None:
    assert parse_directive({"fault": "429"}, Channel.BODY).to_json()["fault"] == "429"
    assert parse_directive({"fault": "rate_limit"}, Channel.BODY).to_json()["fault"] == "rate_limit"
    assert parse_directive({"fault": FaultKind.HANG}, Channel.BODY).fault == Failure(
        kind=FaultKind.HANG
    )


def test_delay_is_unset_by_default() -> None:
    assert Directive(fault=Failure(kind=FaultKind.SLOW)).delay_ms is None


def test_iterations_sum_the_message_ones() -> None:
    directive = parse_directive(
        {
            "input": 99,
            "iterations": [
                {"type": "message", "input": 10, "output": 1, "cache_read": 2, "cache_write": 3},
                {"type": "advisor_message", "model": "advisor", "input": 500, "output": 50},
                {"type": "message", "input": 5, "output": 4},
            ],
        }
    )
    assert iteration_usage(directive) == (15, 5, 2, 3)
    assert iteration_usage(Directive()) == (10, 5, 0, 0)


def test_to_json_keeps_every_key_a_test_writes() -> None:
    directive = parse_directive({"tag": "t", "tool_calls": [{"name": "f", "input": {"a": 1}}]})
    as_json = directive.to_json()
    assert as_json["tag"] == "t"
    assert as_json["tool_calls"] == [{"name": "f", "input": {"a": 1}}]
    assert as_json["fail_on"] == []
    assert as_json["iterations"] == []
