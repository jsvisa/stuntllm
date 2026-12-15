"""The tables of a configuration that declare providers: read, checked, and layered."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stuntllm.vendors.model_map import ModelMap
from stuntllm.vendors.models import (
    Model,
    Provider,
    Refused,
    TableError,
    Usage,
    UsageRule,
    Vendors,
)
from stuntllm.vendors.tables import parse_model_map, parse_providers, parse_usage

MAP = {
    "gpt-test": {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": 1000,
        "max_output_tokens": 50,
        "supports_reasoning": True,
        "supports_function_calling": False,
        "input_cost_per_token": 1e-06,
    },
    "sample_spec": {"key": "the map's own note, not a model"},
}
"""A model map in LiteLLM's shape, small enough to read."""

BEDROCK = {
    "prefix": "bedrock",
    "protocols": ["bedrock_converse", "bedrock_invoke"],
    "models": {
        "us.anthropic.claude-test-v1:0": {
            "aliases": ["anthropic.claude-test-v1:0"],
            "rules": [],
            "supports_output_config": False,
            "usage": {"output": 64},
        }
    },
}
OPENAI = {
    "prefix": "aggregator",
    "protocols": ["openai_chat", "openai_responses"],
    "models": {
        "gpt-test": {"map": "gpt-test", "protocols": ["openai_chat"], "max_output_tokens": 99},
        "o-test": {},
    },
    "usage": {"reasoning_share": 0.25},
}
UNMAPPED = {
    **OPENAI,
    "models": {
        "gpt-test": {"protocols": ["openai_chat"], "max_output_tokens": 99},
        "o-test": {},
    },
}
"""The same provider with no model reading the map, for a configuration that names none."""


def test_a_provider_is_its_prefix_its_protocols_and_its_models() -> None:
    (provider,) = parse_providers({"bedrock": BEDROCK}, None)
    assert provider == Provider(
        name="bedrock",
        prefix="bedrock",
        protocols=("bedrock_converse", "bedrock_invoke"),
        models=(
            Model(
                id="us.anthropic.claude-test-v1:0",
                aliases=("anthropic.claude-test-v1:0",),
                flags={"supports_output_config": False},
                usage=UsageRule(output=64),
            ),
        ),
    )
    # A model is found by its id and by an alias, and by nothing else.
    assert provider.model("anthropic.claude-test-v1:0") is provider.models[0]
    assert provider.model("anthropic.claude-other-v1:0") is None
    # A rule pack nothing built is refused by name, as a key nothing knows is.
    with pytest.raises(TableError) as raised:
        parse_providers({"a": {**BEDROCK, "models": {"m": {"rules": ["nope"]}}}}, None)
    assert raised.value.problem.startswith(
        "[providers.a.models.\"m\"]: rules: no rule pack is named 'nope'"
    )


def test_a_providers_flags_start_from_the_model_map_and_its_own_win(tmp_path: Path) -> None:
    path = tmp_path / "model_prices_and_context_window.json"
    path.write_text(json.dumps(MAP), encoding="utf-8")
    model_map = ModelMap.load(path)
    assert model_map.source == str(path)

    (provider,) = parse_providers({"aggregator": OPENAI}, model_map)
    mapped, plain = provider.models
    # The map's `supports_*` and limits are the model's; the table's own key wins.
    assert mapped.flags == {
        "supports_reasoning": True,
        "supports_function_calling": False,
        "max_input_tokens": 1000,
        "max_output_tokens": 99,
    }
    assert (mapped.supports("reasoning"), mapped.supports("tool_choice")) == (True, False)
    assert plain.flags == {}
    # The table's protocols narrow the provider's; a model that names none takes them all.
    narrowed = mapped.takes("openai_responses", provider.protocols)
    every = plain.takes("openai_responses", provider.protocols)
    assert (narrowed, every) == (False, True)


def test_a_model_map_is_named_by_its_table_and_read_from_nowhere_else(tmp_path: Path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(MAP), encoding="utf-8")
    model_map = parse_model_map({"litellm": str(path)})
    assert model_map is not None
    assert model_map.flags_of("gpt-test", "[providers.x]") == {
        "supports_reasoning": True,
        "supports_function_calling": False,
        "max_input_tokens": 1000,
        "max_output_tokens": 50,
    }
    assert parse_model_map({}) is None
    with pytest.raises(TableError) as raised:
        model_map.flags_of("gpt-missing", "[providers.x]")
    assert raised.value.problem == "[providers.x]: map: the model map has no entry 'gpt-missing'"

    path.unlink()
    with pytest.raises(TableError, match="could not be read"):
        parse_model_map({"litellm": str(path)})
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(TableError, match="expected a JSON object of entries"):
        parse_model_map({"litellm": str(path)})
    with pytest.raises(TableError, match=r"\[model_map\]: unknown key 'other'"):
        parse_model_map({"other": "x"})


def test_a_model_that_names_a_map_entry_needs_a_model_map() -> None:
    with pytest.raises(TableError) as raised:
        parse_providers({"aggregator": OPENAI}, None)
    assert raised.value.problem == (
        '[providers.aggregator.models."gpt-test"]: map: names an entry, but no [model_map] '
        "names the model map's file"
    )


def test_unknown_models_are_refused_unless_the_provider_answers_them() -> None:
    (strict,) = parse_providers({"a": BEDROCK}, None)
    (lenient,) = parse_providers({"a": {**BEDROCK, "unknown_models": "answer"}}, None)
    vendors = Vendors((strict, lenient), UsageRule())
    refused = vendors.model(strict, "bedrock_converse", "never-listed")
    assert refused == Refused(strict, "never-listed", missing_model=True)
    admitted = vendors.model(lenient, "bedrock_converse", "never-listed")
    assert admitted is not None
    assert not isinstance(admitted, Refused)
    # An answered unknown is a model of the provider's protocols, with no rules of its own.
    assert admitted.model == Model(id="never-listed")
    assert admitted.model.takes("bedrock_invoke", lenient.protocols)


def test_usage_is_layered_the_file_under_the_provider_under_the_model() -> None:
    vendors = Vendors(
        parse_providers({"aggregator": UNMAPPED}, None), UsageRule(output=300, reasoning_share=0.8)
    )
    provider = vendors.providers[0]
    assert vendors.usage_for(provider) == UsageRule(output=300, reasoning_share=0.25).resolved()
    mapped, plain = provider.models
    assert vendors.usage_for(provider, mapped).output == 300
    assert vendors.usage_for(provider, plain).reasoning_share == 0.25
    # A key no table holds keeps its default.
    assert parse_usage({}) == UsageRule()
    assert parse_usage({"output": 0}).resolved() == Usage(output=0, reasoning_share=0.5)
    assert UsageRule(output=1).resolved().output == 1


def test_a_request_is_admitted_by_its_label_its_protocol_and_its_model() -> None:
    (bedrock,) = parse_providers({"bedrock": BEDROCK}, None)
    (aggregator,) = parse_providers({"aggregator": UNMAPPED}, None)
    (team,) = parse_providers({"team": {**BEDROCK, "prefix": "team/bedrock"}}, None)
    vendors = Vendors((bedrock, aggregator, team))

    assert vendors.declared is True
    assert Vendors().declared is False
    # The longest prefix that fits names the provider; a segment has to match whole.
    assert vendors.named("bedrock").name == "bedrock"
    assert vendors.named("bedrock/dep-1").name == "bedrock"
    assert vendors.named("team/bedrock/dep-1").name == "team"
    assert vendors.named("bedrocks") is None
    assert vendors.named("") is None

    admitted = vendors.admit("bedrock/dep-1", "bedrock_converse")
    assert admitted == bedrock
    refused = vendors.admit("nowhere", "bedrock_converse")
    assert refused == Refused(
        None,
        "No provider is declared for the prefix 'nowhere'. The declared prefixes are "
        "aggregator, bedrock and team/bedrock.",
    )
    assert vendors.admit("bedrock", "openai_chat") == Refused(
        bedrock,
        "bedrock does not serve openai_chat. It serves bedrock_converse and bedrock_invoke.",
    )

    model = bedrock.models[0]
    assert vendors.model(bedrock, "bedrock_invoke", model.aliases[0]).model is model
    assert vendors.model(aggregator, "openai_chat", "o-test").model is aggregator.models[1]
    assert vendors.model(aggregator, "openai_responses", "gpt-test") == Refused(
        aggregator, "aggregator serves gpt-test on openai_chat only, not on openai_responses."
    )
    # Nothing is checked for a configuration that declares no provider.
    assert Vendors().admit("anything", "anyone") == Refused(
        None, "No provider is declared for the prefix 'anything'. The declared prefixes are ."
    )


def test_a_prefix_may_not_start_the_way_a_route_does() -> None:
    """The longer route wins over a prefix, so a request meant for the provider would reach
    that route with no label at all. It is said where the server is built, naming one route."""
    routes = ("/v1/messages", "/openai/responses", "/openai/v1/{tail}")
    assert Vendors().shadowed_by(routes) is None
    assert Vendors(parse_providers({"anthropic": BEDROCK}, None)).shadowed_by(routes) is None
    # A prefix of several segments is judged by its first.
    clear = {"a": {"prefix": "team/openai", "protocols": ["x"]}}
    assert Vendors(parse_providers(clear, None)).shadowed_by(routes) is None
    shadowed = {"openai": {"prefix": "openai/team", "protocols": ["x"]}}
    vendors = Vendors(parse_providers(shadowed, None))
    # A route the whole of which the prefix is wins too.
    assert vendors.shadowed_by(routes) == (
        "[providers.openai]: prefix: 'openai' is how the route /openai/responses starts, and "
        "a longer route wins over a prefix: name another"
    )
    one = Vendors(parse_providers({"v1": {"prefix": "v1", "protocols": ["x"]}}, None))
    assert one.shadowed_by(routes) == (
        "[providers.v1]: prefix: 'v1' is how the route /v1/messages starts, and a longer route "
        "wins over a prefix: name another"
    )


def test_every_protocol_a_provider_serves_is_one_the_server_serves() -> None:
    (provider,) = parse_providers({"bedrock": BEDROCK}, None)
    vendors = Vendors((provider,))
    assert vendors.served_by(("bedrock_converse", "bedrock_invoke")) is None
    assert vendors.served_by(("bedrock_converse",)) == (
        "[providers.bedrock]: protocols: no protocol is named 'bedrock_invoke' among those served"
    )
    assert Vendors().served_by(()) is None


@pytest.mark.parametrize(
    ("providers", "problem"),
    [
        ({"a": 1}, "[providers.a]: expected a table, got 1"),
        ({"a": {"protocols": ["x"]}}, "[providers.a]: prefix: Field required"),
        ({"a": {"prefix": "a"}}, "[providers.a]: protocols: Field required"),
        (
            {"a": {"prefix": "a", "protocols": ["x"], "logg": 1}},
            "[providers.a]: unknown key 'logg'",
        ),
        ({"a": {"prefix": 1, "protocols": ["x"]}}, "[providers.a]: prefix: expected text, got 1"),
        (
            {"a": {"prefix": "a//b", "protocols": ["x"]}},
            (
                "[providers.a]: prefix: expected the label's leading segments, such as 'bedrock' "
                "or 'team/bedrock', got 'a//b'"
            ),
        ),
        (
            {"a": {"prefix": "stuntllm/x", "protocols": ["x"]}},
            "[providers.a]: prefix: 'stuntllm' is the control endpoints' own, and a directive's",
        ),
        (
            {"a": {"prefix": "a", "protocols": "x"}},
            "[providers.a]: protocols: expected a list of text, got 'x'",
        ),
        (
            {"a": {"prefix": "a", "protocols": []}},
            "[providers.a]: protocols: expected a list of text, got []",
        ),
        (
            {"a": {"prefix": "a", "protocols": ["x", "x"]}},
            "[providers.a]: protocols: a name is listed twice",
        ),
        (
            {"a": {"prefix": "a", "protocols": ["x"], "unknown_models": True}},
            "[providers.a]: unknown_models: expected 'answer', got True",
        ),
        (
            {"a": {"prefix": "a", "protocols": ["x"]}, "b": {"prefix": "a", "protocols": ["x"]}},
            "[providers.b]: prefix: 'a' is already the prefix of 'a'",
        ),
        (
            {
                "a": {
                    "prefix": "a",
                    "protocols": ["x"],
                    "models": {"m": {"supports_reasoning": 1}},
                }
            },
            '[providers.a.models."m"]: supports_reasoning: expected true or false, got 1',
        ),
        (
            {
                "a": {
                    "prefix": "a",
                    "protocols": ["x"],
                    "models": {"m": {"thinking_budget": [5, 1]}},
                }
            },
            (
                '[providers.a.models."m"]: thinking_budget: expected the budget\'s range, '
                "[least, most], got [5, 1]"
            ),
        ),
        (
            {
                "a": {
                    "prefix": "a",
                    "protocols": ["x"],
                    "models": {"m": {"max_output_tokens": 0}},
                }
            },
            (
                '[providers.a.models."m"]: max_output_tokens: expected a whole number, 1 or '
                "more, got 0"
            ),
        ),
        (
            {
                "a": {
                    "prefix": "a",
                    "protocols": ["x"],
                    "models": {"m": {"aliases": ["n"]}, "n": {}},
                }
            },
            "[providers.a.models.\"n\"]: 'n' already names the model 'm'",
        ),
        (
            {"a": {"prefix": "a", "protocols": ["x"], "usage": {"output": -1}}},
            "[providers.a.usage]: output: expected a whole number, 0 or more, got -1",
        ),
        (
            {"a": {"prefix": "a", "protocols": ["x"], "usage": {"reasoning_share": 2}}},
            "[providers.a.usage]: reasoning_share: expected a number from 0 to 1, got 2",
        ),
    ],
)
def test_a_table_that_cannot_be_used_names_its_key(
    providers: dict[str, object], problem: str
) -> None:
    with pytest.raises(TableError) as raised:
        parse_providers(providers, None)
    assert raised.value.problem == problem


@pytest.mark.parametrize(
    ("table", "problem"),
    [
        (1, "[usage]: expected a table, got 1"),
        ({"nope": 1}, "[usage]: unknown key 'nope'"),
        ({"output": "many"}, "[usage]: output: expected a whole number, 0 or more, got 'many'"),
        ({"output": True}, "[usage]: output: expected a whole number, 0 or more, got True"),
        (
            {"reasoning_share": "half"},
            "[usage]: reasoning_share: expected a number from 0 to 1, got 'half'",
        ),
    ],
)
def test_a_usage_table_is_checked_key_by_key(table: object, problem: str) -> None:
    with pytest.raises(TableError) as raised:
        parse_usage(table)
    assert raised.value.problem == problem
