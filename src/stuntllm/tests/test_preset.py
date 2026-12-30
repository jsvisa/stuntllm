"""The vendor preset: what it declares, how a file's keys beat it, and that it serves."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anthropic
import httpx
import openai
import pytest

from stuntllm.cli import build_parser
from stuntllm.config import Settings, load_config
from stuntllm.conftest import SIGV4_IN_FORM
from stuntllm.presets import PRESETS
from stuntllm.server import build_app
from stuntllm.testing import Running, running
from stuntllm.tests.test_config import listening

PREFIXES = {
    "aggregator": "aggregator",
    "anthropic": "anthropic",
    "bedrock": "bedrock",
    "deepseek": "ds",
}
"""Each provider of the preset, by the prefix it is reached under."""

OVERRIDDEN = """\
preset = "vendors"

[usage]
output = 50

[providers.deepseek.models."deepseek-own"]
aliases = ["deepseek-alias"]

[providers.anthropic.models."claude-haiku-4-5"]
supports_output_config = true
"""


def ask(content: str = "hello") -> list[dict[str, Any]]:
    return [{"role": "user", "content": content}]


def test_the_preset_declares_the_common_vendors() -> None:
    assert PRESETS == ("vendors",)
    held = load_config(None, preset="vendors")
    vendors = held["vendors"]
    assert held["log_capacity"] == 20000
    assert (vendors.usage.output, vendors.usage.reasoning_share) == (200, 0.5)
    assert {p.name: p.prefix for p in vendors.providers} == PREFIXES
    by_name = {p.name: p for p in vendors.providers}
    assert by_name["bedrock"].protocols == ("bedrock_converse", "bedrock_invoke")
    assert by_name["anthropic"].protocols == ("anthropic_messages",)
    assert by_name["deepseek"].protocols == ("openai_compatible",)
    assert by_name["aggregator"].protocols == (
        "openai_chat",
        "openai_responses",
        "anthropic_messages",
        "system_one",
    )
    # A few current models each, by public ids, and a rule pack where one applies.
    assert [m.id for m in by_name["anthropic"].models] == [
        "claude-sonnet-4-6",
        "claude-opus-4-7",
        "claude-haiku-4-5",
    ]
    assert [m.id for m in by_name["bedrock"].models] == [
        "us.anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-opus-4-7",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    ]
    assert [m.id for m in by_name["deepseek"].models][:2] == [
        "deepseek-chat",
        "deepseek-reasoner",
    ]
    models = {m.id: m for m in by_name["aggregator"].models}
    assert set(models) >= {"gpt-5", "o3", "claude-sonnet-4-6", "deepseek-chat", "typesafe/jev-1.13"}
    served = ("anthropic_messages", "openai_chat", "openai_responses")
    # Each model is served on some of the aggregator's protocols only.
    assert models["gpt-5"].takes("openai_responses", served) is True
    assert models["gpt-5"].takes("anthropic_messages", served) is False
    assert models["claude-sonnet-4-6"].takes("openai_chat", served) is True
    assert models["claude-sonnet-4-6"].takes("openai_responses", served) is False
    assert models["claude-sonnet-4-6"].rules == (
        "anthropic-thinking-adaptive",
        "anthropic-thinking-budget",
    )
    assert models["gpt-5"].rules == ("openai-reasoning",)
    # It serves: every protocol is one this build has, and no prefix is how a route starts.
    assert build_app(vendors=vendors, access_log=False).codecs


def test_a_files_keys_beat_the_presets_table_by_table(tmp_path: Path) -> None:
    path = tmp_path / "stuntllm.toml"
    path.write_text(OVERRIDDEN, encoding="utf-8")
    settings = Settings(**load_config(path))
    vendors = settings.vendors
    # The preset's key stands where the file is silent.
    assert settings.log_capacity == 20000
    assert vendors.usage.output == 50
    by_name = {p.name: p for p in vendors.providers}
    # A model the file adds, beside the preset's own; a flag it sets over one.
    assert [m.id for m in by_name["deepseek"].models] == [
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek-flash",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "deepseek-own",
    ]
    assert by_name["deepseek"].model("deepseek-alias") is not None
    haiku = by_name["anthropic"].model("claude-haiku-4-5")
    assert haiku is not None
    assert haiku.supports("output_config") is True
    # What the file did not name is the preset's still.
    assert haiku.aliases == ("claude-haiku-4-5-20251001",)
    assert haiku.rules == ("anthropic-thinking-budget",)


def test_the_preset_flag_is_offered_and_names_the_presets() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--preset", "nope"])
    assert build_parser().parse_args(["--preset", "vendors"]).preset == "vendors"


@pytest.fixture(scope="session")
def preset() -> Iterator[Running]:
    mock = running(preset="vendors")
    try:
        yield mock
    finally:
        mock.stop()


def test_every_provider_of_the_preset_is_served_where_its_client_reaches_it(
    preset: Running,
) -> None:
    url = preset.url
    claude = anthropic.Anthropic(base_url=f"{url}/anthropic", api_key="x", max_retries=0)
    gpt = openai.OpenAI(base_url=f"{url}/aggregator/v1", api_key="x", max_retries=0)
    deepseek = openai.OpenAI(base_url=f"{url}/ds/deepseek", api_key="x", max_retries=0)
    try:
        message = claude.messages.create(model="claude-haiku-4-5", max_tokens=64, messages=ask())
        completion = gpt.chat.completions.create(
            model="gpt-5", messages=ask(), max_completion_tokens=64
        )
        # A reasoning model answers 200 tokens, half of them reasoning.
        reasoning = gpt.chat.completions.create(model="gpt-5", messages=ask())
        reasoner = deepseek.chat.completions.create(model="deepseek-reasoner", messages=ask())
        with pytest.raises(openai.NotFoundError):
            gpt.chat.completions.create(model="gpt-nope", messages=ask())
        with pytest.raises(openai.BadRequestError, match="Model Not Exist"):
            deepseek.chat.completions.create(model="deepseek-nope", messages=ask())
    finally:
        claude.close()
        gpt.close()
        deepseek.close()
    with httpx.Client(base_url=url, timeout=15) as client:
        bedrock = client.post(
            "/bedrock/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/converse",
            json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            headers={"Authorization": SIGV4_IN_FORM},
        )
        on_aggregator = client.post(
            "/aggregator/v1/messages",
            json={"model": "claude-sonnet-4-6", "max_tokens": 64, "messages": ask()},
        )
        # The decision model, at OpenRouter's path under the aggregator's prefix.
        judge = {
            "state": "[[stuntllm:" + '{"decision": {"probabilities": {"advantage": 0.8}}}' + "]]",
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Pick.",
                    "criteria": {"advantage": "A wins", "no_advantage": None},
                }
            },
        }
        decided = client.post(
            "/aggregator/api/alpha/decisions", json={"model": "typesafe/jev-1.13", **judge}
        )
        unknown_judge = client.post(
            "/aggregator/api/alpha/decisions", json={"model": "typesafe/nope", **judge}
        )
    assert message.usage.output_tokens == 64
    assert completion.usage.completion_tokens == 64
    assert reasoning.usage.completion_tokens == 200
    assert reasoning.usage.completion_tokens_details.reasoning_tokens == 100
    assert reasoner.choices[0].message.model_extra["reasoning_content"]
    assert bedrock.status_code == 200
    assert bedrock.json()["usage"]["outputTokens"] == 200
    assert on_aggregator.status_code == 200
    assert on_aggregator.json()["usage"]["output_tokens"] == 64
    assert decided.status_code == 200
    assert decided.json()["answers"]["route"]["choice"] == "advantage"
    assert unknown_judge.status_code == 404
    # Every entry names its provider, each refusal included.
    assert {entry["provider"] for entry in preset.requests()} == set(PREFIXES)


def test_the_command_serves_the_preset_from_its_flag() -> None:
    with (
        listening("--preset", "vendors") as base_url,
        httpx.Client(base_url=base_url, timeout=10) as client,
    ):
        answer = client.post(
            "/anthropic/v1/messages",
            json={"model": "claude-haiku-4-5", "max_tokens": 32, "messages": ask()},
        )
        health = client.get("/stuntllm/health").json()
    assert answer.status_code == 200
    assert answer.json()["usage"]["output_tokens"] == 32
    assert health["ok"] is True


def test_the_preset_is_package_data() -> None:
    """The package ships the file beside its code, read the way an installed package is."""
    from importlib.resources import files

    text = files("stuntllm.presets").joinpath("vendors.toml").read_text(encoding="utf-8")
    assert "[providers.bedrock]" in text


def test_no_claude_of_the_preset_takes_a_mid_conversation_system_message() -> None:
    """None of them is among the models Anthropic lists for it
    (https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages)."""
    claude = [
        model
        for provider in load_config(None, preset="vendors")["vendors"].providers
        for model in provider.models
        if "claude" in model.id
    ]
    assert len(claude) == 9
    assert {model.switch("mid_conversation_system") for model in claude} == {False}
