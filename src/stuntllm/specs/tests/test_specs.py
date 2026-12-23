"""The specs framework: what it refuses, in whose words, at which path."""

from __future__ import annotations

from stuntllm.specs import (
    array,
    boolean,
    discriminated,
    integer,
    mapping,
    nullable,
    number,
    string,
)
from stuntllm.specs.anthropic_messages import validate as validate_anthropic
from stuntllm.specs.anthropic_messages import validate_count, validate_vertex
from stuntllm.specs.bedrock_converse import validate as validate_converse
from stuntllm.specs.bedrock_converse import validate_stream as validate_converse_stream
from stuntllm.specs.openai_chat import validate


def test_a_type_violation_names_the_path_and_both_types() -> None:
    problems = validate(
        {"model": "gpt-4o", "temperature": "hot", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert problems == ["$.temperature: expected int or float, got str"]


def test_a_role_outside_the_enum_is_named_with_the_enum() -> None:
    problems = validate({"model": "gpt-4o", "messages": [{"role": "wizard", "content": "hi"}]})
    assert "'wizard'" in problems[0]
    for role in ("developer", "system", "user", "assistant", "tool", "function"):
        assert repr(role) in problems[0]


def test_an_invented_argument_is_refused_in_openais_words() -> None:
    problems = validate(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "my_weird_param": 9}
    )
    assert problems == ["Unrecognized request argument supplied: my_weird_param"]


def test_a_missing_required_parameter_is_refused_in_openais_words() -> None:
    problems = validate({"model": "gpt-4o"})
    assert problems == ["Missing required parameter: 'messages'"]


def test_a_number_out_of_range_and_a_boolean_as_number_both_refused() -> None:
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    assert validate({**body, "temperature": 3}) == ["$.temperature: 3 is above the maximum of 2"]
    assert validate({**body, "n": True}) == ["$.n: expected int, got bool"]


def test_a_map_field_takes_any_key_but_checks_the_values() -> None:
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    assert validate({**body, "logit_bias": {"50256": -100}}) == []
    assert validate({**body, "logit_bias": {"50256": -101}}) == [
        '$.logit_bias["50256"]: -101 is below the minimum of -100'
    ]


def test_an_openai_tool_call_carries_its_function_whole() -> None:
    problems = validate(
        {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call_1", "type": "function", "arguments": "{}"}],
                }
            ],
        }
    )
    # `arguments` is a field of the function, not of the call
    assert problems == [
        '$.messages[0].tool_calls[0].arguments: the name "arguments" is no field of this object',
        '$.messages[0].tool_calls[0].function: the field "function" is required',
    ]


def test_a_null_where_the_spec_takes_one_is_not_a_violation() -> None:
    problems = validate(
        {
            "model": "gpt-4o",
            "messages": [{"role": "assistant", "content": None, "tool_calls": []}],
        }
    )
    assert problems == []


def test_a_discriminated_block_takes_only_the_types_the_vendor_knows() -> None:
    block = discriminated(
        "type",
        {"text": mapping({"type": string(enum=("text",)), "text": string()}, required=("text",))},
    )
    body = mapping({"messages": array(mapping({"content": array(block)}))}, required=("messages",))
    assert body.check({"messages": [{"content": [{"type": "text", "text": "hi"}]}]}) == []
    problems = body.check({"messages": [{"content": [{"type": "thought", "text": "hi"}]}]})
    assert len(problems) == 1
    assert "is not a 'type'" in problems[0]


def test_anthropic_counts_take_a_message_shape_without_an_answers_shape() -> None:
    problems = validate_count({"model": "claude", "messages": [{"role": "user", "content": "hi"}]})
    assert problems == []
    problems = validate_count({"model": "claude", "messages": [], "max_tokens": 16})
    assert problems == ["max_tokens: Extra inputs are not permitted"]
    problems = validate_count({"model": "claude"})
    assert problems == ["messages: Field required"]


def test_an_anthropic_output_config_takes_the_effort_ladder_and_a_format() -> None:
    body = {"model": "claude", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    assert validate_anthropic({**body, "output_config": {"effort": "medium"}}) == []
    whole = {"effort": "max", "format": {"type": "json_schema", "schema": {}}}
    assert validate_anthropic({**body, "output_config": whole}) == []


def test_an_anthropic_output_config_refuses_an_effort_outside_the_ladder() -> None:
    body = {"model": "claude", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    problems = validate_anthropic({**body, "output_config": {"effort": "bogus"}})
    assert len(problems) == 1
    assert "'bogus'" in problems[0]
    for level in ("low", "medium", "high", "xhigh", "max"):
        assert repr(level) in problems[0]


def test_an_anthropic_output_config_refuses_unknown_and_malformed_shapes() -> None:
    body = {"model": "claude", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    assert validate_anthropic({**body, "output_config": {"surprise": True}}) == [
        "output_config.surprise: Extra inputs are not permitted"
    ]
    assert validate_anthropic({**body, "output_config": {"format": {"type": "json_schema"}}}) == [
        "output_config.format.schema: Field required"
    ]


def test_aliases_take_both_spellings_and_report_the_canonical_path() -> None:
    schema = mapping(
        {"topK": integer()}, aliases={"top_k": "topK"}, unknown='Unknown name "{name}" at {where}'
    )
    assert schema.check({"top_k": 5}) == []
    assert schema.check({"topK": 5}) == []
    assert schema.check({"topK": "five"}) == ["$.topK: expected int, got str"]


def test_vendor_wording_comes_from_the_node_that_was_refused() -> None:
    config = mapping(
        {"maxTokens": integer(minimum=1)},
        unknown="The field '{name}' is not a member of {parent}. Valid fields: {valid}.",
    )
    schema = mapping({"generationConfig": config})
    problems = schema.check({"generationConfig": {"top_k": 5}})
    assert problems == [
        "The field 'top_k' is not a member of generationConfig. Valid fields: maxTokens."
    ]


def test_every_problem_is_reported_not_only_the_first() -> None:
    problems = validate({"model": "gpt-4o", "temperature": "hot", "n": 0, "messages": []})
    assert len(problems) == 2
    assert any("temperature" in problem for problem in problems)
    assert any("n" in problem for problem in problems)


def test_a_nested_invented_field_is_refused_where_it_hides() -> None:
    problems = validate(
        {
            "model": "gpt-4o",
            "stream_options": {"include_usage": True, "surprise": True},
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    # nested objects carry the neutral wording; the vendor's words mark the body's top
    assert problems == ['$.stream_options.surprise: the name "surprise" is no field of this object']


def test_nullables_and_helpers_agree_with_their_nodes() -> None:
    assert nullable(string()).check(None) == []
    assert nullable(string()).check(3) == ["$: expected str, got int"]
    assert boolean().check(True) == []
    assert boolean().check(1) == ["$: expected bool, got int"]
    assert number().check(True) == ["$: expected int or float, got bool"]
    assert integer().check(2.5) == ["$: expected int, got float"]
    assert array(string()).check(["a", 3]) == ["$[1]: expected str, got int"]


def test_a_vertex_raw_predict_body_needs_a_version_and_no_model() -> None:
    """On Vertex AI the path carries the model and the body an `anthropic_version`."""
    version = "vertex-2023-10-16"
    body = {"max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
    assert validate_vertex({"anthropic_version": version, **body}) == []
    assert validate_vertex(body) == ["anthropic_version: Field required"]
    # On the Messages API itself the version is no field and the model is a required one.
    assert validate_anthropic({"anthropic_version": version, **body}) == [
        "anthropic_version: Extra inputs are not permitted",
        "model: Field required",
    ]
    assert validate_vertex({"anthropic_version": version, **body, "nope": 1}) == [
        "nope: Extra inputs are not permitted"
    ]


def test_fields_the_spec_diff_found_are_taken() -> None:
    body = {
        "model": "m",
        "messages": [{"role": "assistant", "content": None, "refusal": "no"}],
        "prompt_cache_retention": "24h",
        "stream_options": {"include_obfuscation": False},
        "tools": [{"type": "custom", "custom": {"name": "f"}}],
        "tool_choice": {"type": "allowed_tools", "allowed_tools": {}},
    }
    assert validate(body) == []
    assert validate({**body, "tools": [{"type": "custom"}]}) != []


def test_bedrock_names_the_s3_owner_and_the_stream_alone_takes_its_processing_mode() -> None:
    def body(**location: str) -> dict[str, object]:
        source = {"s3Location": location}
        image = {"image": {"format": "png", "source": source}}
        return {"messages": [{"role": "user", "content": [image]}]}

    assert validate_converse(body(uri="s3://b/k", bucketOwner="123456789012")) == []
    assert validate_converse(body(bucket="b")) != []
    guarded = {**body(uri="s3://b/k"), "guardrailConfig": {"streamProcessingMode": "async"}}
    assert validate_converse_stream(guarded) == []
    assert validate_converse(guarded) != []


def test_a_whole_float_is_an_int_but_a_string_is_not() -> None:
    """SDKs that hold every number as a float write `100.0`. Only Google's proto3 JSON is
    known to take a number in a string."""
    assert integer().check(100.0) == []
    assert integer(minimum=16).check(2.0) == ["$: 2 is below the minimum of 16"]
    assert integer().check("100") == ["$: expected int, got str"]
    assert integer().check(float("inf")) == ["$: expected int, got float"]
