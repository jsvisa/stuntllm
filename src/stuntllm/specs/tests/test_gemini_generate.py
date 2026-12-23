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


@pytest.mark.parametrize(
    "extra",
    [
        {"serviceTier": "flex"},
        {"tools": [{"fileSearch": {}}]},
        {"toolConfig": {"includeServerSideToolInvocations": True}},
        {"generationConfig": {"audioTranscriptionConfig": {}}},
    ],
)
def test_vertex_ai_takes_what_the_gemini_api_has(extra: dict[str, Any]) -> None:
    """No refusal of these by Vertex AI is verified, and the SDK sends them in Vertex mode."""
    assert validate({**HELLO, **extra}) == []
    assert validate_vertex({**HELLO, **extra}) == []


def test_model_config_is_vertex_ais() -> None:
    body = {**HELLO, "generationConfig": {"modelConfig": {}}}
    assert validate_vertex(body) == []
    assert validate(body)


@pytest.mark.parametrize(
    "category", ["HATE", "DANGEROUS_CONTENT", "HARASSMENT", "SEXUALLY_EXPLICIT"]
)
def test_the_image_harm_categories(category: str) -> None:
    setting = {"category": f"HARM_CATEGORY_IMAGE_{category}", "threshold": "BLOCK_NONE"}
    assert validate({**HELLO, "safetySettings": [setting]}) == []
    assert validate_vertex({**HELLO, "safetySettings": [setting]}) == []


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


ONE_OF_EACH: dict[str, Any] = {
    "system_instruction": {"parts": {"text": "Be a cat."}},
    "contents": {"parts": {"text": "Hello"}},
    "safetySettings": {"category": "harm_category_harassment", "threshold": "block_none"},
    "tools": {"functionDeclarations": {"name": "f"}},
    "toolConfig": {"functionCallingConfig": {"mode": "auto", "allowedFunctionNames": "f"}},
    "generationConfig": {"stopSequences": "x", "responseModalities": "text"},
}
"""The shapes of Google's `rest/system_instruction.sh` and `rest/function_calling.sh`
(github.com/google-gemini/api-examples), in every list and enum of the request."""


def test_one_object_stands_for_a_list_and_an_enum_takes_any_case() -> None:
    assert validate(ONE_OF_EACH) == []
    assert validate_vertex(ONE_OF_EACH) == []


def test_an_enum_takes_its_number() -> None:
    body = {**HELLO, "toolConfig": {"functionCallingConfig": {"mode": 1}}}
    assert validate({**body, "generationConfig": {"responseModalities": [1]}}) == []
    assert validate_vertex(body) == []


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"contents": {"text": "hi"}}, 'Unknown name "text"'),
        ({**HELLO, "toolConfig": {"functionCallingConfig": {"mode": "sometimes"}}}, "'sometimes'"),
    ],
)
def test_a_lone_object_and_an_enum_are_still_checked(body: dict[str, Any], said: str) -> None:
    for check in (validate, validate_vertex):
        assert said in check(body)[0]
