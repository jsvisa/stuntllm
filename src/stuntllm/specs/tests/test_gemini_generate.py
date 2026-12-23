"""The `generateContent` request specs: what each of Google's APIs takes and refuses."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs.gemini_generate import validate, validate_vertex

HELLO: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"contents": "hi"}, "$.contents: expected list, got str"),
        ({**HELLO, "temperature": 1}, 'Unknown name "temperature"'),
        ({**HELLO, "generationConfig": {"max_tokens": 1}}, 'Unknown name "max_tokens"'),
        ({"generationConfig": {}}, 'Missing required field "contents"'),
        ({"contents": [{"parts": [{"image_url": "u"}]}]}, 'Unknown name "image_url"'),
    ],
)
def test_what_both_refuse(body: dict[str, Any], said: str) -> None:
    for check in (validate, validate_vertex):
        assert said in check(body)[0]


@pytest.mark.parametrize(
    "body",
    [
        HELLO,
        {**HELLO, "systemInstruction": None, "generationConfig": {"temperature": None}},
        {**HELLO, "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]}},
        {**HELLO, "generation_config": {"thinking_config": {"thinking_level": "LOW"}}},
        {"contents": [{"parts": [{"inline_data": {"mime_type": "image/png", "data": ""}}]}]},
        {**HELLO, "tools": [{"googleSearch": {"timeRangeFilter": {}}}, {"urlContext": {}}]},
    ],
)
def test_what_both_take(body: dict[str, Any]) -> None:
    assert validate(body) == []
    assert validate_vertex(body) == []


@pytest.mark.parametrize(
    "extra",
    [
        {"modelArmorConfig": {}},
        {"generationConfig": {"audioTimestamp": True}},
        {"tools": [{"enterpriseWebSearch": {}}]},
    ],
)
def test_what_is_vertex_ais_alone(extra: dict[str, Any]) -> None:
    assert validate({**HELLO, **extra})
    assert validate_vertex({**HELLO, **extra}) == []


@pytest.mark.parametrize("extra", [{"serviceTier": "flex"}, {"tools": [{"fileSearch": {}}]}])
def test_what_is_the_gemini_apis_alone(extra: dict[str, Any]) -> None:
    assert validate({**HELLO, **extra}) == []
    assert validate_vertex({**HELLO, **extra})


@pytest.mark.parametrize(
    "config",
    [
        {"topK": 40.0},
        {"maxOutputTokens": "100", "candidateCount": 1.0, "seed": "7", "logprobs": 2.0},
        {"temperature": "0.5", "topP": "1", "thinkingConfig": {"thinkingBudget": "-1"}},
    ],
)
def test_proto3_json_writes_a_number_three_ways(config: dict[str, Any]) -> None:
    body = {**HELLO, "generationConfig": config}
    assert validate(body) == []
    assert validate_vertex(body) == []


@pytest.mark.parametrize(
    "config",
    [{"maxOutputTokens": 1.5}, {"maxOutputTokens": "many"}, {"temperature": "3"}, {"seed": True}],
)
def test_what_is_still_not_that_number(config: dict[str, Any]) -> None:
    body = {**HELLO, "generationConfig": config}
    assert validate(body)
    assert validate_vertex(body)
