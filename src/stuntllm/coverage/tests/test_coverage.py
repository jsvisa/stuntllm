"""The coverage table: a row for every operation of every registered protocol, and no more
said of one than was seen."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from stuntllm import coverage
from stuntllm.coverage.__main__ import main
from stuntllm.coverage.pytest_plugin import sdk_of
from stuntllm.protocols.base import Codec, Route
from stuntllm.protocols.registry import default_codecs


def rows(table: coverage.Table) -> Iterator[tuple[str, coverage.Row]]:
    for protocol in table.protocols:
        for row in protocol.operations:
            yield protocol.name, row


def test_every_registered_protocol_and_route_has_a_row() -> None:
    codecs = default_codecs()
    table = coverage.build(codecs)
    assert [protocol.name for protocol in table.protocols] == [codec.name for codec in codecs]
    listed = {(name, route) for name, row in rows(table) for route in row.routes}
    for codec in codecs:
        for route in codec.routes():
            assert (codec.name, f"{route.method} {route.path}") in listed


class Unlisted(Codec):
    name = "unlisted"

    def routes(self) -> tuple[Route, ...]:
        return ()


def test_a_codec_without_a_row_is_an_error() -> None:
    with pytest.raises(coverage.CoverageError, match="unlisted"):
        coverage.build([*default_codecs(), Unlisted()])


def test_the_table_says_which_operations_are_held_to_a_spec() -> None:
    held = {(name, row.operation) for name, row in rows(coverage.build()) if row.request_spec}
    assert {
        ("openai_chat", "chat"),
        ("openai_responses", "responses"),
        ("azure_openai", "responses"),
        ("anthropic_messages", "messages"),
        ("anthropic_messages", "count_tokens"),
        ("vertex_ai", "raw_predict"),
        ("bedrock_converse", "converse"),
        ("azure_openai", "chat"),
        ("gemini", "generate"),
        ("gemini", "stream"),
        ("vertex_ai", "generate"),
        ("openai_embeddings", "embeddings"),
        ("azure_openai", "embeddings"),
        ("bedrock_invoke", "invoke"),
        ("bedrock_invoke", "invoke_stream"),
    } <= held
    assert ("bedrock_converse", "count_tokens") not in held


def test_observations_are_added_to_their_row_and_no_other() -> None:
    seen = [
        coverage.Observation(protocol="openai_chat", operation="chat", sdk="openai"),
        coverage.Observation(protocol="openai_chat", operation="chat", target="litellm"),
        coverage.Observation(protocol="openai_chat", operation="chat", target="litellm"),
    ]
    table = coverage.build(observations=seen)
    assert table.observed
    found = {(name, row.operation): row for name, row in rows(table) if row.sdks or row.targets}
    assert list(found) == [("openai_chat", "chat")]
    assert found["openai_chat", "chat"].sdks == ["openai"]
    assert found["openai_chat", "chat"].targets == ["litellm"]
    assert not coverage.build().observed


def test_the_command_writes_the_table(tmp_path: Path) -> None:
    observed = tmp_path / "observed" / "one.json"
    coverage.save(
        coverage.Observations(
            observations=[
                coverage.Observation(protocol="gemini", operation="embed", sdk="google-genai")
            ]
        ),
        observed,
    )
    out = tmp_path / "coverage.json"
    assert main(["--observed", str(observed.parent), "--out", str(out)]) == 0
    table = coverage.read(out)
    assert table.observed
    assert table.summary()["pinned_samples"] == 0
    assert main(["--observed", str(tmp_path / "absent.json")]) == 2


@pytest.mark.parametrize(
    ("header", "value", "sdk"),
    [
        ("user-agent", "OpenAI/Python 2.1.0", "openai"),
        ("user-agent", "Anthropic/Python 0.60.0", "anthropic"),
        ("user-agent", "Boto3/1.40 md/Botocore#1.40", "boto3"),
        ("x-goog-api-client", "google-genai-sdk/1.0 gl-python/3.11", "google-genai"),
        ("x-fern-sdk-name", "cohere", "cohere"),
        ("user-agent", "python-httpx/0.28", None),
    ],
)
def test_an_sdk_is_known_by_its_own_header(header: str, value: str, sdk: str | None) -> None:
    assert sdk_of(((header, value),)) == sdk
