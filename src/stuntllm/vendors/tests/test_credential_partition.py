"""Two credentials behind one gateway: what `partition_by_credential` makes visible.

A provider's prompt cache belongs to one account, and a thinking block of some models works
only in the account that produced it: https://platform.claude.com/docs/en/build-with-claude/
preserved-thinking ("Accounts and cloud platforms") says the API drops such a block in any
other account, and the request does not fail. With the switch on, the mock takes each
credential for an account.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from stuntllm.core.credentials import fingerprint
from stuntllm.core.signatures import SIGNATURE_PREFIX
from stuntllm.testing import Running, running
from stuntllm.vendors.rules.signatures import portable

BOUND_MODEL = "claude-sonnet-5-6"
PORTABLE_MODEL = "claude-opus-5-5"
MARK = '[[stuntllm:{"thinking": "%s", "text": "done", "cache": "auto"}]]' % ("hmm " * 600)
LONG = "Context. " * 600
BREAKPOINT = {"type": "ephemeral"}


@pytest.fixture(scope="module")
def partitioned() -> Iterator[Running]:
    mock = running(partition_by_credential=True)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture(autouse=True)
def fresh(partitioned: Running) -> None:
    httpx.post(f"{partitioned.url}/stuntllm/reset").raise_for_status()


def user(text: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "text", "text": text, "cache_control": BREAKPOINT}],
    }


FIRST = user(LONG + MARK)


def send(mock: Running, key: str, model: str, messages: list[Any], **body: Any) -> httpx.Response:
    return httpx.post(
        f"{mock.url}/v1/messages",
        headers={"x-api-key": key} if key else {},
        json={
            "model": model,
            "max_tokens": 4000,
            "thinking": {"type": "adaptive"},
            "messages": messages,
            **body,
        },
    )


def two_turns(
    mock: Running, first: str, second: str, model: str = BOUND_MODEL
) -> tuple[dict[str, Any], dict[str, Any]]:
    one = send(mock, first, model, [FIRST]).json()
    replay = [FIRST, {"role": "assistant", "content": one["content"]}, user("And now? " + MARK)]
    two = send(mock, second, model, replay)
    assert two.status_code == 200, two.text
    return one["usage"], two.json()["usage"]


def prompt_tokens(usage: dict[str, Any]) -> int:
    return (
        usage["input_tokens"]
        + usage["cache_read_input_tokens"]
        + usage["cache_creation_input_tokens"]
    )


def dropped(mock: Running) -> list[int]:
    entries = httpx.get(f"{mock.url}/stuntllm/requests").json()["requests"]
    return [entry.get("dropped_thinking", 0) for entry in entries]


def test_the_same_key_reads_the_cache_and_keeps_the_thinking(partitioned: Running) -> None:
    one, two = two_turns(partitioned, "key-a", "key-a")

    assert two["cache_read_input_tokens"] == one["cache_creation_input_tokens"] > 0
    assert dropped(partitioned) == [0, 0]


def test_another_key_reads_no_cache_and_loses_the_thinking(partitioned: Running) -> None:
    _, same = two_turns(partitioned, "key-a", "key-a")
    httpx.post(f"{partitioned.url}/stuntllm/reset").raise_for_status()
    _, other = two_turns(partitioned, "key-a", "key-b")

    assert other["cache_read_input_tokens"] == 0
    assert prompt_tokens(same) - prompt_tokens(other) >= 600  # the thinking block's tokens
    assert dropped(partitioned) == [0, 1]


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-opus-5", "claude-haiku-4-5"])
def test_a_portable_models_block_is_kept(partitioned: Running, model: str) -> None:
    _, two = two_turns(partitioned, "key-a", "key-b", model=model)

    assert two["cache_read_input_tokens"] == 0  # the cache is still the other account's
    assert dropped(partitioned) == [0, 0]


def test_the_producing_model_decides_not_the_reading_one(partitioned: Running) -> None:
    one = send(partitioned, "key-a", BOUND_MODEL, [FIRST]).json()
    replay = [FIRST, {"role": "assistant", "content": one["content"]}, user("And now? " + MARK)]

    assert send(partitioned, "key-b", PORTABLE_MODEL, replay).status_code == 200
    assert dropped(partitioned) == [0, 1]


def test_no_credential_is_its_own_account(partitioned: Running) -> None:
    _, again = two_turns(partitioned, "", "")
    assert again["cache_read_input_tokens"] > 0

    httpx.post(f"{partitioned.url}/stuntllm/reset").raise_for_status()
    _, keyed = two_turns(partitioned, "", "key-a")
    assert keyed["cache_read_input_tokens"] == 0
    assert dropped(partitioned) == [0, 1]


def test_a_bearer_token_is_the_same_account_as_the_same_key(partitioned: Running) -> None:
    one = send(partitioned, "key-a", BOUND_MODEL, [FIRST]).json()
    answer = httpx.post(
        f"{partitioned.url}/v1/messages",
        headers={"authorization": "Bearer key-a"},
        json={
            "model": BOUND_MODEL,
            "max_tokens": 4000,
            "messages": [
                FIRST,
                {"role": "assistant", "content": one["content"]},
                user("x " + MARK),
            ],
        },
    )

    assert answer.status_code == 200
    assert answer.json()["usage"]["cache_read_input_tokens"] > 0


def test_a_forged_block_from_another_key_is_still_refused(partitioned: Running) -> None:
    one = send(partitioned, "key-a", BOUND_MODEL, [FIRST]).json()
    thinking = {**one["content"][0], "signature": SIGNATURE_PREFIX + "x.y"}
    mock = running(
        partition_by_credential=True,
        providers={
            "a": {
                "prefix": "a",
                "protocols": ["anthropic_messages"],
                "models": {BOUND_MODEL: {"rules": ["anthropic-signatures"]}},
            }
        },
    )
    with mock:
        refused = httpx.post(
            f"{mock.url}/a/v1/messages",
            headers={"x-api-key": "key-b"},
            json={
                "model": BOUND_MODEL,
                "max_tokens": 4000,
                "messages": [
                    FIRST,
                    {"role": "assistant", "content": [thinking]},
                    user("x " + MARK),
                ],
            },
        )

    assert refused.status_code == 400
    assert "Invalid `signature`" in refused.json()["error"]["message"]


def test_converse_loses_the_block_under_another_access_key(partitioned: Running) -> None:
    def converse(access_key: str, messages: list[Any]) -> httpx.Response:
        return httpx.post(
            f"{partitioned.url}/model/anthropic.{BOUND_MODEL}-v1:0/converse",
            headers={
                "authorization": f"AWS4-HMAC-SHA256 Credential={access_key}/20261225/us-east-1/"
                f"bedrock/aws4_request, SignedHeaders=host, Signature={'0' * 64}"
            },
            json={
                "messages": messages,
                "additionalModelRequestFields": {"thinking": {"type": "adaptive"}},
            },
        )

    first = {
        "role": "user",
        "content": [{"text": LONG + MARK}, {"cachePoint": {"type": "default"}}],
    }
    one = converse("AKIAONE", [first]).json()["output"]["message"]
    replay = [first, one, {"role": "user", "content": [{"text": "And now?"}]}]

    assert converse("AKIAONE", replay).status_code == 200
    assert converse("AKIATWO", replay).status_code == 200
    assert dropped(partitioned) == [0, 0, 1]


def payload_of(signature: str) -> dict[str, str]:
    payload = signature.removeprefix(SIGNATURE_PREFIX).rpartition(".")[0]
    data: dict[str, str] = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    return data


def test_a_signature_and_the_log_hold_a_hash_and_never_the_key(partitioned: Running) -> None:
    one = send(partitioned, "sk-very-secret", BOUND_MODEL, [FIRST]).json()
    held = payload_of(one["content"][0]["signature"])

    assert held["credential"] == fingerprint((("x-api-key", "sk-very-secret"),), ())
    assert len(held["credential"]) == 12
    assert "sk-very-secret" not in json.dumps(held)
    assert "sk-very-secret" not in httpx.get(f"{partitioned.url}/stuntllm/requests").text


def test_off_by_default_nothing_of_the_credential_is_kept() -> None:
    with running() as mock:
        one = send(mock, "key-a", BOUND_MODEL, [FIRST]).json()
        replay = [FIRST, {"role": "assistant", "content": one["content"]}, user("And now? " + MARK)]
        two = send(mock, "key-b", BOUND_MODEL, replay).json()
        counts = dropped(mock)

    assert set(payload_of(one["content"][0]["signature"])) == {
        "text",
        "tools",
        "system",
        "messages",
    }
    assert two["usage"]["cache_read_input_tokens"] > 0
    assert counts == [0, 0]


@pytest.mark.parametrize(
    ("headers", "query", "value"),
    [
        ((("api-key", "k"),), (), "k"),
        ((("x-goog-api-key", "k"),), (), "k"),
        ((("authorization", "Bearer k"),), (), "k"),
        ((("authorization", "AWS4-HMAC-SHA256 Credential=k/20261225/r/s/aws4_request"),), (), "k"),
        ((), (("key", "k"),), "k"),
        ((("sec-websocket-protocol", "realtime, openai-insecure-api-key.k"),), (), "k"),
    ],
)
def test_every_form_of_a_credential_is_read(
    headers: tuple[tuple[str, str], ...], query: tuple[tuple[str, str], ...], value: str
) -> None:
    assert fingerprint(headers, query) == fingerprint((("x-api-key", value),), ())
    assert fingerprint(headers, query) != fingerprint((), ())


@pytest.mark.parametrize(
    ("model", "kept"),
    [
        ("claude-opus-5-5", True),
        ("us.anthropic.claude-opus-5-5-20261101-v1:0", True),
        ("claude-fable-5.1", True),
        ("claude-sonnet-5", True),
        ("claude-sonnet-4-20250514", True),
        ("claude-haiku-4-5@20251001", True),
        ("claude-3-5-sonnet-20241022", True),
        ("claude-fable-5-2", False),
        ("claude-opus-5-6", False),
        ("claude-sonnet-5-6", False),
        ("claude-sonnet-5.5", False),
        ("claude-haiku-5-5", False),
        # Inferred: a model no page speaks of.
        ("claude-opus-7", False),
        ("some-model", False),
    ],
)
def test_which_models_blocks_move_between_accounts(model: str, kept: bool) -> None:
    assert portable(model) is kept
