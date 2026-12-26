"""A subscription's limit where a protocol has no way to say it: the plain rate limit.

Only Anthropic Messages and OpenAI Responses answer `usage_limit` in their own format; every
other protocol gives the 429 it already has, and the registry is checked to stay that way.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from stuntllm.core.directives import parse_directive
from stuntllm.core.faults import SUBSCRIPTION_LIMITS, ErrorKind
from stuntllm.core.plan import RequestDescription, build_plan
from stuntllm.protocols.azure_openai.codec import AzureOpenAICodec
from stuntllm.protocols.base import Codec
from stuntllm.protocols.openai_compatible.codec import OpenAICompatibleCodec
from stuntllm.protocols.registry import default_codecs

CODECS = default_codecs()
NATIVE = [codec for codec in CODECS if codec.answers]


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


FALLBACK = [
    (
        "/v1/chat/completions",
        lambda extra: {
            "model": "gpt-test",
            "messages": [{"role": "user", "content": f"hi {marker(**extra)}"}],
        },
        lambda body: body["error"]["code"] == "rate_limit_exceeded",
    ),
    (
        "/deepseek/chat/completions",
        lambda extra: {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": f"hi {marker(**extra)}"}],
        },
        lambda body: body["error"]["type"] == "rate_limit_error",
    ),
    (
        "/v1beta/models/gemini-test:generateContent",
        lambda extra: {"contents": [{"parts": [{"text": f"hi {marker(**extra)}"}]}]},
        lambda body: body["error"]["status"] == "RESOURCE_EXHAUSTED",
    ),
    (
        "/model/test/converse",
        lambda extra: {
            "messages": [{"role": "user", "content": [{"text": f"hi {marker(**extra)}"}]}]
        },
        lambda body: "error" not in body,
    ),
]
"""Each protocol's own 429, told by what its body says."""


@pytest.mark.parametrize(
    ("path", "body_of", "own_error"), FALLBACK, ids=["chat", "deepseek", "gemini", "converse"]
)
def test_a_limit_with_no_native_answer_is_a_plain_rate_limit(
    http: httpx.Client, signed: dict[str, str], path: str, body_of: Any, own_error: Any
) -> None:
    for fault in ("usage_limit", "usage_not_included"):
        response = http.post(path, json=body_of({"fault": fault}), headers=signed)
        assert response.status_code == 429, response.text
        assert own_error(response.json()), response.text
        assert "retry-after" in response.headers
        assert not [
            name for name in response.headers if "-unified-" in name or name.startswith("x-codex-")
        ]


def test_only_two_protocols_answer_a_limit_in_their_own_format() -> None:
    assert [codec.name for codec in NATIVE] == ["anthropic_messages", "openai_responses"]


def test_the_same_two_have_usage_headers() -> None:
    assert [codec.name for codec in CODECS if codec.usage_headers] == [
        "anthropic_messages",
        "openai_responses",
    ]


def test_a_codec_answers_only_kinds_a_subscription_sends() -> None:
    for codec in CODECS:
        assert codec.answers <= SUBSCRIPTION_LIMITS


@pytest.mark.parametrize("codec", NATIVE, ids=lambda codec: codec.name)
def test_a_native_answer_is_a_429_json_object_without_retry_after(codec: Codec) -> None:
    for kind in codec.answers:
        plan = build_plan(
            parse_directive({"fault": kind.value}),
            RequestDescription(protocol=codec.name),
            answers=codec.answers,
        )
        response = codec.limit_error(plan)
        assert response.status == 429
        assert isinstance(json.loads(response.body), dict), "a JSON object"
        assert not [name for name, _ in response.headers if name.lower() == "retry-after"]


def test_without_the_answers_a_limit_is_a_plain_rate_limit_everywhere() -> None:
    for codec in CODECS:
        plan = build_plan(
            parse_directive({"fault": "usage_limit"}),
            RequestDescription(protocol=codec.name),
        )
        assert plan.error is ErrorKind.RATE_LIMIT


def test_the_compatible_codecs_stay_out() -> None:
    assert AzureOpenAICodec().usage_headers == ()
    assert OpenAICompatibleCodec().answers == frozenset()
