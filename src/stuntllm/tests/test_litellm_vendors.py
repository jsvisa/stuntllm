"""LiteLLM as the gateway, against the vendor preset: each of its four providers.

Pinned on LiteLLM 1.113.2. The mock runs with `preset = "vendors"`, and a deployment's
`api_base` is the mock's address and a provider's prefix, exactly as it would be set on a
real gateway. Each test reads what reached the mock from its request log, the provider it
reached named in every entry, and what LiteLLM handed the client.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from stuntllm.testing import Running, running
from stuntllm.tests.litellm_compat import chat, configure, litellm

configure()

ANTHROPIC = {"model": "anthropic/claude-haiku-4-5", "api_base": "{url}/anthropic", "api_key": "x"}
OPENAI = {"model": "openai/gpt-5", "api_base": "{url}/aggregator/v1", "api_key": "x"}
BEDROCK = {
    "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "aws_bedrock_runtime_endpoint": "{url}/bedrock",
    "aws_region_name": "us-east-1",
    "aws_access_key_id": "AKIAFAKEFAKEFAKEFAKE",
    "aws_secret_access_key": "fake",
}
DEEPSEEK = {"model": "deepseek/deepseek-chat", "api_base": "{url}/ds/deepseek", "api_key": "x"}
ANTHROPIC_ON_AGGREGATOR = {
    "model": "anthropic/claude-sonnet-4-6",
    "api_base": "{url}/aggregator",
    "api_key": "x",
}
"""A deployment's arguments for each provider, with `{url}` where the mock's URL goes."""

OVER_MAX = "`max_tokens` must be greater than `thinking.budget_tokens`."


@pytest.fixture(scope="session")
def vendors() -> Iterator[Running]:
    mock = running(preset="vendors", log_capacity=10_000)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def vendor_url(vendors: Running) -> Iterator[str]:
    vendors.reset()
    yield vendors.url
    vendors.reset()


def newest(mock: Running, path_part: str) -> dict[str, Any]:
    """The newest logged request whose path holds `path_part`."""
    found = [entry for entry in mock.requests() if path_part in entry["path"]]
    assert found, f"no request reached the mock with {path_part!r} in its path"
    return found[-1]


def test_an_anthropic_model_reaches_the_anthropic_provider(
    vendors: Running, vendor_url: str
) -> None:
    answer = chat(vendor_url, ANTHROPIC, max_tokens=64)
    entry = newest(vendors, "/v1/messages")
    assert (entry["path"], entry["label"], entry["provider"]) == (
        "/anthropic/v1/messages",
        "anthropic",
        "anthropic",
    )
    assert entry["model"] == "claude-haiku-4-5"
    # No directive anywhere: the text is made from the request, and the usage counted from it.
    assert answer.choices[0].finish_reason == "length"
    assert answer.usage.completion_tokens == 64
    assert entry["answer"]["text"] == answer.choices[0].message.content


def test_an_unknown_model_is_not_found_through_the_gateway(
    vendors: Running, vendor_url: str
) -> None:
    unknown = {**ANTHROPIC, "model": "anthropic/claude-nope"}
    with pytest.raises(litellm.NotFoundError, match="model: claude-nope"):
        chat(vendor_url, unknown)
    entry = newest(vendors, "/v1/messages")
    assert (entry["status"], entry["provider"], entry["answer"]) == (404, "anthropic", None)


def test_the_anthropic_rule_pack_refuses_what_anthropic_would(
    vendors: Running, vendor_url: str
) -> None:
    """A budget under the limit is refused at the mock, in Anthropic's own words."""
    thinking = {"type": "enabled", "budget_tokens": 1024}
    with pytest.raises(litellm.BadRequestError, match="budget_tokens"):
        chat(
            vendor_url,
            ANTHROPIC,
            max_tokens=1024,
            thinking=thinking,
            allowed_openai_params=["thinking"],
        )
    entry = newest(vendors, "/v1/messages")
    assert (entry["status"], entry["body"]["thinking"]) == (400, thinking)


def test_a_gpt_model_reaches_the_aggregator_on_its_openai_routes(
    vendors: Running, vendor_url: str
) -> None:
    answer = chat(vendor_url, OPENAI, max_completion_tokens=64)
    entry = newest(vendors, "/v1/chat/completions")
    assert (entry["path"], entry["provider"]) == (
        "/aggregator/v1/chat/completions",
        "aggregator",
    )
    assert answer.usage.completion_tokens == 64
    # The gateway reads the same model map and refuses the effort itself, before any request
    # leaves, and the allow-list does not open that check (LiteLLM 1.113.2). It can then never
    # catch the map's own mistake. A client with no such check reaches the mock's refusal, as
    # the OpenAI SDK does in the rule packs' tests.
    before = len(vendors.requests())
    for extra in ({}, {"allowed_openai_params": ["reasoning_effort"]}):
        with pytest.raises(
            litellm.UnsupportedParamsError, match="xhigh is not supported for gpt-5"
        ):
            chat(vendor_url, OPENAI, reasoning_effort="xhigh", **extra)
    assert len(vendors.requests()) == before
    # An effort the model takes reaches the mock, and is answered.
    chat(vendor_url, OPENAI, reasoning_effort="minimal", max_completion_tokens=32)
    assert newest(vendors, "/v1/chat/completions")["body"]["reasoning_effort"] == "minimal"


def test_a_bedrock_model_reaches_the_bedrock_provider(vendors: Running, vendor_url: str) -> None:
    answer = chat(vendor_url, BEDROCK, max_tokens=64)
    entry = newest(vendors, "/converse")
    assert entry["path"].endswith(
        "/bedrock/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/converse"
    )
    assert (entry["label"], entry["provider"]) == ("bedrock", "bedrock")
    assert answer.usage.completion_tokens == 64
    assert entry["usage"]["output_tokens"] == 64


def test_deepseek_models_reach_the_deepseek_provider(vendors: Running, vendor_url: str) -> None:
    answer = chat(vendor_url, DEEPSEEK, max_tokens=64)
    entry = newest(vendors, "/deepseek/")
    # The prefix is `ds`, and the route names the provider after it.
    assert entry["label"] == "ds"
    assert "/ds/deepseek/" in entry["path"]
    assert entry["provider"] == "deepseek"
    assert answer.usage.completion_tokens == 64
    reasoner = chat(vendor_url, {**DEEPSEEK, "model": "deepseek/deepseek-reasoner"})
    assert reasoner.usage.completion_tokens == 200
    # DeepSeek's own answer to a model it does not serve, which the gateway hands on.
    with pytest.raises(litellm.BadRequestError, match="Model Not Exist"):
        chat(vendor_url, {**DEEPSEEK, "model": "deepseek/deepseek-nope"})


def test_an_anthropic_model_reaches_the_aggregator_on_its_messages_route(
    vendors: Running, vendor_url: str
) -> None:
    answer = chat(vendor_url, ANTHROPIC_ON_AGGREGATOR, max_tokens=64)
    entry = newest(vendors, "/v1/messages")
    assert (entry["path"], entry["label"], entry["provider"]) == (
        "/aggregator/v1/messages",
        "aggregator",
        "aggregator",
    )
    assert entry["model"] == "claude-sonnet-4-6"
    assert answer.usage.completion_tokens == 64


def test_every_provider_of_the_preset_is_reachable_with_one_base(
    vendors: Running, vendor_url: str
) -> None:
    """The four deployments side by side on one mock: each reaches its own provider."""
    chat(vendor_url, ANTHROPIC, max_tokens=32)
    chat(vendor_url, OPENAI, max_completion_tokens=32)
    chat(vendor_url, BEDROCK, max_tokens=32)
    chat(vendor_url, DEEPSEEK, max_tokens=32)
    assert [entry["provider"] for entry in vendors.requests()] == [
        "anthropic",
        "aggregator",
        "bedrock",
        "deepseek",
    ]


ANSWER_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city", "days"],
            "additionalProperties": False,
        },
    },
}


@pytest.mark.parametrize("provider", [ANTHROPIC, OPENAI], ids=["anthropic", "openai"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_structured_output_comes_back_as_json(
    vendor_url: str, provider: dict[str, Any], stream: bool
) -> None:
    answer = chat(vendor_url, provider, response_format=ANSWER_FORMAT, stream=stream)
    if stream:
        content = "".join(chunk.choices[0].delta.content or "" for chunk in answer)
    else:
        content = answer.choices[0].message.content
    assert json.loads(content) == {"city": "", "days": 0}


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("provider", [ANTHROPIC, OPENAI], ids=["anthropic", "openai"])
def test_a_named_tool_choice_comes_back_as_a_call(
    vendor_url: str, provider: dict[str, Any], stream: bool
) -> None:
    schema = ANSWER_FORMAT["json_schema"]["schema"]
    answer = chat(
        vendor_url,
        provider,
        tools=[{"type": "function", "function": {"name": "f", "parameters": schema}}],
        tool_choice={"type": "function", "function": {"name": "f"}},
        stream=stream,
    )
    if stream:
        arguments = "".join(
            call.function.arguments or ""
            for chunk in answer
            for call in chunk.choices[0].delta.tool_calls or []
        )
    else:
        (call,) = answer.choices[0].message.tool_calls
        arguments = call.function.arguments
    assert json.loads(arguments) == {"city": "", "days": 0}
