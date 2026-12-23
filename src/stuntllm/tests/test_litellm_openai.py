"""LiteLLM's OpenAI adapter: what it sends upstream and what the client gets back.

Pinned on LiteLLM 1.113.2. The OpenAI routes here are the `openai/` prefix's, which the
gateway also serves to every OpenAI-compatible provider.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

import pytest

from stuntllm.tests.litellm_compat import (
    ANTHROPIC,
    O_SERIES,
    OPENAI,
    chat,
    configure,
    litellm,
    upstream,
)

configure()

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def test_a_completion_comes_back_with_the_scripted_text_and_usage(
    server_url, registry_server
) -> None:
    marker = '[[stuntllm:{"input": 1000, "output": 200, "cache_read": 300, "text": "Hello!"}]]'
    answer = chat(server_url, OPENAI, messages=[{"role": "user", "content": f"hi {marker}"}])
    assert answer.choices[0].message.content == "Hello!"
    assert answer.usage.prompt_tokens == 1000
    assert answer.usage.completion_tokens == 200
    assert answer.usage.prompt_tokens_details.cached_tokens == 300


def test_max_completion_tokens_reaches_upstream_verbatim(server_url, registry_server) -> None:
    chat(server_url, OPENAI, max_completion_tokens=77)
    assert upstream(registry_server, "chat/completions")["max_completion_tokens"] == 77


def test_max_tokens_reaches_upstream_verbatim(server_url, registry_server) -> None:
    chat(server_url, OPENAI, max_tokens=88)
    assert upstream(registry_server, "chat/completions")["max_tokens"] == 88


def test_an_o_series_model_gets_max_tokens_renamed(server_url, registry_server) -> None:
    """OpenAI's reasoning models want `max_completion_tokens`; the gateway renames for them."""
    chat(server_url, O_SERIES, max_tokens=64)
    body = upstream(registry_server, "chat/completions")
    assert body["max_completion_tokens"] == 64
    assert "max_tokens" not in body


def test_provider_specific_params_are_refused_upstream(server_url, registry_server) -> None:
    """LiteLLM's documented design: a param it does not know is treated as provider-specific
    and sent in the body (https://docs.litellm.ai/docs/completion/provider_specific_params).

    The mock reads OpenAI's request schema, so it refuses the body the way api.openai.com
    does — 400 `Unrecognized request argument supplied`, naming the parameter. A gateway
    that lets clients choose parameters must filter them before LiteLLM sees them
    (`drop_params`, `additional_drop_params`, `extra_body.allowed_openai_params`): this pin
    holds that line, and fails the other way if LiteLLM ever starts validating.
    """
    with pytest.raises(litellm.BadRequestError) as raised:
        chat(server_url, OPENAI, top_k=40, my_weird_param={"x": 1})
    assert "Unrecognized request argument supplied: top_k" in str(raised.value)


def test_a_stream_ends_with_a_usage_chunk_when_asked(server_url, registry_server) -> None:
    chunks = list(chat(server_url, OPENAI, stream=True, stream_options={"include_usage": True}))
    carried = [chunk for chunk in chunks if getattr(chunk, "usage", None) is not None]
    assert carried, "no chunk carried usage"
    assert carried[-1].usage.prompt_tokens == 10
    text = "".join(c.choices[0].delta.content or "" for c in chunks if getattr(c, "choices", None))
    assert text == "ok"


def test_a_429_fault_maps_to_rate_limit_error(server_url, registry_server) -> None:
    marker = '[[stuntllm:{"fault": "429", "retry_after": 7}]]'
    with pytest.raises(litellm.RateLimitError):
        chat(server_url, OPENAI, messages=[{"role": "user", "content": f"hi {marker}"}])
    entry = [e for e in registry_server.requests() if "chat/completions" in e["path"]][-1]
    assert entry["status"] == 429


def test_scripted_tool_calls_reach_the_client(server_url, registry_server) -> None:
    marker = '[[stuntllm:{"tool_calls": [{"name": "get_weather", "input": {"city": "SF"}}]}]]'
    answer = chat(server_url, OPENAI, messages=[{"role": "user", "content": f"hi {marker}"}])
    calls = answer.choices[0].message.tool_calls
    assert calls is not None
    assert calls[0].function.name == "get_weather"
    assert calls[0].function.arguments == '{"city":"SF"}'


def test_the_log_never_holds_the_credential(server_url, registry_server) -> None:
    """The gateway's key is the mock's business only: headers are redacted on the way in."""
    chat(server_url, OPENAI)
    for entry in registry_server.requests():
        assert entry["headers"].get("authorization") == "<redacted>"
        assert entry["headers"].get("x-api-key") != "x"


def test_the_anthropic_route_still_works_beside_the_openai_one(server_url, registry_server) -> None:
    """One mock, two protocols: the gateway's two upstreams do not disturb each other."""
    openai_answer = chat(server_url, OPENAI)
    anthropic_answer = chat(server_url, ANTHROPIC)
    assert openai_answer.choices[0].message.content == "ok"
    assert anthropic_answer.choices[0].message.content == "ok"


# --- the parameter grid ---
#
# One row per documented Chat Completions parameter: what the client names, the upstream
# body carries unchanged. Observed on LiteLLM 1.113.2 and, identical, on the 1.108 LTS line.


@pytest.mark.parametrize(
    ("kwargs", "key", "expected"),
    [
        pytest.param({"temperature": 0.5}, "temperature", 0.5, id="temperature"),
        pytest.param({"top_p": 0.9}, "top_p", 0.9, id="top_p"),
        pytest.param({"presence_penalty": 0.3}, "presence_penalty", 0.3, id="presence_penalty"),
        pytest.param({"frequency_penalty": 0.2}, "frequency_penalty", 0.2, id="frequency_penalty"),
        pytest.param({"seed": 42}, "seed", 42, id="seed"),
        pytest.param({"user": "u1"}, "user", "u1", id="user"),
        pytest.param({"logprobs": True}, "logprobs", True, id="logprobs"),
        pytest.param({"top_logprobs": 2}, "top_logprobs", 2, id="top_logprobs"),
        pytest.param({"n": 2}, "n", 2, id="n"),
        pytest.param({"stop": "END"}, "stop", "END", id="stop-as-string"),
        pytest.param({"stop": ["A", "B"]}, "stop", ["A", "B"], id="stop-as-list"),
        pytest.param(
            {"response_format": {"type": "json_object"}},
            "response_format",
            {"type": "json_object"},
            id="response-format-json-object",
        ),
        pytest.param(
            {"response_format": {"type": "text"}},
            "response_format",
            {"type": "text"},
            id="response-format-text",
        ),
        pytest.param(
            {"tool_choice": "none", "tools": TOOLS},
            "tool_choice",
            "none",
            id="tool-choice-none",
        ),
        pytest.param(
            {"tool_choice": "auto", "tools": TOOLS},
            "tool_choice",
            "auto",
            id="tool-choice-auto",
        ),
        pytest.param(
            {"tool_choice": {"type": "function", "function": {"name": "f"}}, "tools": TOOLS},
            "tool_choice",
            {"type": "function", "function": {"name": "f"}},
            id="tool-choice-named",
        ),
        pytest.param(
            {"parallel_tool_calls": True, "tools": TOOLS},
            "parallel_tool_calls",
            True,
            id="parallel-tool-calls",
        ),
    ],
)
def test_openai_params_reach_upstream_verbatim(
    server_url, registry_server, kwargs, key, expected
) -> None:
    """Every documented Chat Completions parameter lands in the upstream body unchanged."""
    chat(server_url, OPENAI, **kwargs)
    assert upstream(registry_server, "chat/completions")[key] == expected


def test_a_developer_role_reaches_upstream_as_system(server_url, registry_server) -> None:
    """OpenAI renamed the role `developer`; the gateway sends the API the role it still
    calls `system` upstream (LiteLLM 1.113.2)."""
    chat(
        server_url,
        OPENAI,
        messages=[{"role": "developer", "content": "be brief"}, {"role": "user", "content": "hi"}],
    )
    body = upstream(registry_server, "chat/completions")
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert body["messages"][1]["role"] == "user"


def test_an_image_part_reaches_upstream_as_a_file_reference(server_url, registry_server) -> None:
    """The data URL is not carried verbatim: the mock's file reference (`content_type` and
    `size`) stands in the body where the base64 was, so the log holds no image bytes."""
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
        "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    marker = '[[stuntllm:{"input": 60, "image_tokens": 50, "tag": "img"}]]'
    chat(
        server_url,
        OPENAI,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
                    {"type": "text", "text": marker},
                ],
            }
        ],
    )
    content = upstream(registry_server, "chat/completions")["messages"][0]["content"]
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": {"content_type": "image/png", "size": 70}},
    }
    entry = registry_server.requests(tag="img")[-1]
    assert entry["usage"]["input_tokens"] == 60


def test_a_tool_conversation_round_trips_verbatim(server_url, registry_server) -> None:
    """A full turn — the call, the result — reaches the OpenAI route unchanged, except the
    gateway omits the assistant message's `content: null` where the client named it
    (LiteLLM 1.113.2)."""
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "the answer"},
    ]
    chat(server_url, OPENAI, messages=messages, tools=TOOLS)
    assert upstream(registry_server, "chat/completions")["messages"] == [
        messages[0],
        {"role": "assistant", "tool_calls": messages[1]["tool_calls"]},
        messages[2],
    ]


def test_scripted_reasoning_tokens_reach_the_client(server_url, registry_server) -> None:
    marker = '[[stuntllm:{"reasoning": 30}]]'
    answer = chat(server_url, OPENAI, messages=[{"role": "user", "content": marker}])
    assert answer.usage.completion_tokens_details.reasoning_tokens == 30


def test_n_does_not_multiply_the_requests(server_url, registry_server) -> None:
    """`n: 2` goes upstream once and hands back one choice: the gateway repeats nothing,
    so a client asking for two answers pays for one and gets one (LiteLLM 1.113.2)."""
    answer = chat(server_url, OPENAI, n=2)
    assert len(answer.choices) == 1
    assert len(registry_server.requests()) == 1


def test_a_stream_carries_the_finish_reason(server_url, registry_server) -> None:
    chunks = list(chat(server_url, OPENAI, stream=True))
    reasons = [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices]
    assert reasons[-1] == "stop"


def test_an_o_series_model_rejects_temperature(server_url, registry_server) -> None:
    """The gateway refuses before any request leaves: OpenAI's reasoning models take no
    `temperature`, and with `drop_params` off the caller must drop it (LiteLLM 1.113.2)."""
    with pytest.raises(litellm.UnsupportedParamsError):
        chat(server_url, O_SERIES, temperature=0.5)
    assert registry_server.requests() == []


# --- reasoning and the allow-list ---
#
# Observed on LiteLLM 1.113.2 and, identical, on the 1.108 LTS line.


DEEPSEEK = {"model": "openai/custom-reasoner", "api_base": "{url}/deepseek/v1", "api_key": "x"}
"""An OpenAI-compatible vendor that does take `thinking`: the mock's DeepSeek profile
route, reading the same wire OpenAI does plus the vendor's reasoning switch."""

RESPONDER_COST = {
    "max_tokens": 8192,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
    "litellm_provider": "openai",
    "mode": "chat",
}
"""The cost-map entry a Responses-route model needs before the gateway judges it. An absent
entry gates nothing."""

LINE = tuple(int(part) for part in importlib.metadata.version("litellm").split(".")[:2])
SILENCE_REFUSES = LINE < (1, 114)
"""Whether an entry that does not mention `supports_reasoning` refuses an effort. Up to
LiteLLM 1.113 it does, as `False` does; from 1.114 only an explicit `False` refuses."""


def responses(url: str, **over: Any) -> Any:
    """One Responses-API call for an `openai/` model on the mock."""
    return litellm.responses(
        timeout=30,
        input="hi",
        model="openai/custom-responder",
        api_base=f"{url}/v1",
        api_key="x",
        **over,
    )


def test_thinking_is_refused_until_the_caller_allow_lists_it(server_url, registry_server) -> None:
    """`thinking` is no Chat Completions parameter, so the gateway refuses it in place —
    no request leaves, and the refusal names the escape hatch, `allowed_openai_params`.
    Named, the parameter rides to the one vendor on the wire that accepts it
    (LiteLLM 1.113.2)."""
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        chat(server_url, DEEPSEEK, thinking={"type": "enabled"})
    assert "allowed_openai_params" in str(raised.value)
    assert registry_server.requests() == []
    answer = chat(
        server_url, DEEPSEEK, thinking={"type": "enabled"}, allowed_openai_params=["thinking"]
    )
    assert answer.choices[0].message.content == "ok"
    assert upstream(registry_server, "deepseek")["thinking"] == {"type": "enabled"}


def test_the_responses_route_gates_reasoning_on_the_cost_map(
    server_url, registry_server, monkeypatch
) -> None:
    """On the Responses route the cost map judges `reasoning.effort`: a model whose entry
    says `supports_reasoning: False` is refused with none of the request leaving, one the map
    does not know at all gates nothing, and `allowed_openai_params` overrides the map's
    verdict. An entry without the flag is `SILENCE_REFUSES` (LiteLLM 1.108.33 to 1.115.0)."""
    responses(server_url, reasoning={"effort": "low"})
    assert upstream(registry_server, "responses")["reasoning"] == {"effort": "low"}

    monkeypatch.setitem(
        litellm.model_cost, "custom-responder", {**RESPONDER_COST, "supports_reasoning": False}
    )
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        responses(server_url, reasoning={"effort": "low"})
    assert "supports_reasoning" in str(raised.value)
    assert len(registry_server.requests()) == 1  # only the first call's

    monkeypatch.setitem(litellm.model_cost, "custom-responder", dict(RESPONDER_COST))
    if SILENCE_REFUSES:
        with pytest.raises(litellm.UnsupportedParamsError):
            responses(server_url, reasoning={"effort": "low"})
        assert len(registry_server.requests()) == 1
    else:
        responses(server_url, reasoning={"effort": "low"})
        assert len(registry_server.requests()) == 2
        assert upstream(registry_server, "responses")["reasoning"] == {"effort": "low"}

    monkeypatch.setitem(
        litellm.model_cost, "custom-responder", {**RESPONDER_COST, "supports_reasoning": True}
    )
    responses(server_url, reasoning={"effort": "low"})
    assert upstream(registry_server, "responses")["reasoning"] == {"effort": "low"}
    responses(server_url, reasoning={"effort": "low"}, allowed_openai_params=["reasoning"])
    assert upstream(registry_server, "responses")["reasoning"] == {"effort": "low"}


def test_a_router_deployment_declares_reasoning_in_model_info(
    server_url, registry_server, monkeypatch
) -> None:
    """A `Router` deployment carries the same judgment in its own `model_info`: with
    `supports_reasoning: False` the effort is refused, with `True` the call goes out, and
    without the flag it is `SILENCE_REFUSES`. The Router registers its deployments in the cost
    map, so the test removes what it added (LiteLLM 1.108.33 to 1.115.0)."""
    deployment = {
        "model_name": "responder",
        "litellm_params": {
            "model": "openai/custom-responder",
            "api_base": f"{server_url}/v1",
            "api_key": "x",
        },
    }

    def ask(**model_info: bool) -> None:
        known = set(litellm.model_cost)
        try:
            router = litellm.Router(model_list=[{**deployment, "model_info": model_info}])
            router.responses(model="responder", input="hi", reasoning={"effort": "low"}, timeout=30)
        finally:
            for name in set(litellm.model_cost) - known:
                litellm.model_cost.pop(name, None)

    with pytest.raises(litellm.UnsupportedParamsError):
        ask(supports_reasoning=False)
    if SILENCE_REFUSES:
        with pytest.raises(litellm.UnsupportedParamsError):
            ask()
        assert registry_server.requests() == []
    else:
        ask()
        assert len(registry_server.requests()) == 1
    ask(supports_reasoning=True)
    assert upstream(registry_server, "responses")["reasoning"] == {"effort": "low"}


def test_the_responses_route_carries_store_and_prompt_cache_key_ungated(
    server_url, registry_server
) -> None:
    """`store` and `prompt_cache_key` are no reasoning: on the Responses route they ride
    for a model the map says nothing about (LiteLLM 1.113.2)."""
    responses(server_url, store=False, prompt_cache_key="cache-k1")
    body = upstream(registry_server, "responses")
    assert body["store"] is False
    assert body["prompt_cache_key"] == "cache-k1"


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        pytest.param("400", litellm.BadRequestError, id="400"),
        pytest.param("unauthorized", litellm.AuthenticationError, id="401"),
        pytest.param("429", litellm.RateLimitError, id="429"),
        pytest.param("500", litellm.InternalServerError, id="500"),
        pytest.param("529", litellm.ServiceUnavailableError, id="529"),
    ],
)
def test_fault_statuses_map_to_exception_types(server_url, registry_server, fault, error) -> None:
    """The mock's fault statuses come back as the exception class a gateway client is told
    to catch (LiteLLM 1.113.2)."""
    messages = [{"role": "user", "content": f'hi [[stuntllm:{{"fault": "{fault}"}}]]'}]
    with pytest.raises(error):
        chat(server_url, OPENAI, messages=messages)
