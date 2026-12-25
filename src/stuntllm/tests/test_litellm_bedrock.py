"""LiteLLM's Bedrock adapter against a mocked runtime endpoint: Converse, its stream, Invoke.

Pinned on LiteLLM 1.113.2. The endpoint override is `aws_bedrock_runtime_endpoint` (or the
`AWS_BEDROCK_RUNTIME_ENDPOINT` secret); boto3's own `AWS_ENDPOINT_URL` is not consulted,
which is why a plain environment redirect of the gateway lands on the real AWS instead.
"""

from __future__ import annotations

import pytest

from stuntllm.tests.litellm_compat import (
    BEDROCK,
    TITAN,
    args,
    chat,
    configure,
    litellm,
    upstream,
    upstream_path,
)

configure()

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def litellm_embedding(url: str) -> object:
    """One Titan embedding through LiteLLM. The provider's arguments carry the model."""
    return litellm.embedding(input=["hello"], timeout=30, **args(TITAN, url))


def test_a_converse_call_reaches_the_model_route(server_url, registry_server) -> None:
    answer = chat(server_url, BEDROCK)
    assert answer.choices[0].message.content == "ok"
    assert upstream_path(registry_server, "converse").endswith(
        "/model/us.anthropic.claude-3-5-sonnet-20240620-v1:0/converse"
    )


def test_top_k_lands_in_the_additional_model_request_fields(server_url, registry_server) -> None:
    """Converse's `inferenceConfig` has no `top_k`; the gateway carries it beside the
    documented fields, which is where AWS says a vendor-specific one goes."""
    chat(server_url, BEDROCK, top_k=3)
    body = upstream(registry_server, "converse")
    assert body["additionalModelRequestFields"] == {"top_k": 3}
    assert "top_k" not in body.get("inferenceConfig", {})


def test_stop_maps_to_stop_sequences(server_url, registry_server) -> None:
    chat(server_url, BEDROCK, stop=["END"])
    assert upstream(registry_server, "converse")["inferenceConfig"]["stopSequences"] == ["END"]


def test_tool_choice_required_maps_to_any(server_url, registry_server) -> None:
    chat(server_url, BEDROCK, tools=TOOLS, tool_choice="required")
    assert upstream(registry_server, "converse")["toolConfig"]["toolChoice"] == {"any": {}}


def test_a_converse_stream_comes_back_in_chunks(server_url, registry_server) -> None:
    chunks = list(chat(server_url, BEDROCK, stream=True))
    assert len(chunks) > 1
    last = chunks[-1].choices[0].finish_reason if chunks[-1].choices else None
    assert last in (None, "stop")


def test_a_titan_embedding_is_an_invoke_with_usage(server_url, registry_server) -> None:
    answer = litellm_embedding(server_url)
    vector = answer.data[0]
    embedding = vector["embedding"] if isinstance(vector, dict) else vector.embedding
    assert len(embedding) == 1024
    assert answer.usage.prompt_tokens == 10
    assert upstream_path(registry_server, "invoke").endswith(
        "/model/amazon.titan-embed-text-v2:0/invoke"
    )


# --- the parameter grid ---
#
# Each row is a behavior of the Converse adapter observed on LiteLLM 1.113.2 and,
# identical, on the 1.108 LTS line.


@pytest.mark.parametrize(
    ("kwargs", "key", "expected"),
    [
        pytest.param({"temperature": 0.5}, "temperature", 0.5, id="temperature"),
        pytest.param({"top_p": 0.9}, "topP", 0.9, id="top_p"),
        pytest.param({"max_tokens": 77}, "maxTokens", 77, id="max_tokens"),
    ],
)
def test_sampling_params_lands_in_the_inference_config(
    server_url, registry_server, kwargs, key, expected
) -> None:
    chat(server_url, BEDROCK, **kwargs)
    assert upstream(registry_server, "converse")["inferenceConfig"][key] == expected


def test_a_tool_definition_defaults_its_description_to_the_name(
    server_url, registry_server
) -> None:
    """The OpenAI definition has no description; the gateway fills Converse's required one
    with the tool's own name (LiteLLM 1.113.2) — a shape a strict upstream might refuse."""
    chat(server_url, BEDROCK, tools=TOOLS)
    assert upstream(registry_server, "converse")["toolConfig"]["tools"] == [
        {
            "toolSpec": {
                "name": "f",
                "description": "f",
                "inputSchema": {"json": {"type": "object", "properties": {}, "required": []}},
            }
        }
    ]


def test_a_named_tool_choice_names_the_tool(server_url, registry_server) -> None:
    choice = {"type": "function", "function": {"name": "f"}}
    chat(server_url, BEDROCK, tools=TOOLS, tool_choice=choice)
    assert upstream(registry_server, "converse")["toolConfig"]["toolChoice"] == {
        "tool": {"name": "f"}
    }


def test_a_system_message_is_lifted_to_the_system_field(server_url, registry_server) -> None:
    """Converse keeps the instruction out of the conversation: the gateway lifts it to the
    top-level `system` list (LiteLLM 1.113.2)."""
    chat(
        server_url,
        BEDROCK,
        messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
    )
    body = upstream(registry_server, "converse")
    assert body["system"] == [{"text": "be brief"}]
    assert [message["role"] for message in body["messages"]] == ["user"]


def test_a_tool_conversation_becomes_tool_use_and_tool_result(server_url, registry_server) -> None:
    """The call arrives as a `toolUse` block, the result as a `toolResult` one whose
    content is a list of text parts (LiteLLM 1.113.2)."""
    chat(
        server_url,
        BEDROCK,
        tools=TOOLS,
        messages=[
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"a": 1}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "the answer"},
        ],
    )
    body = upstream(registry_server, "converse")
    assert body["messages"][1]["content"] == [
        {"toolUse": {"toolUseId": "call_1", "name": "f", "input": {"a": 1}}}
    ]
    assert body["messages"][2]["role"] == "user"
    assert body["messages"][2]["content"] == [
        {"toolResult": {"toolUseId": "call_1", "content": [{"text": "the answer"}]}}
    ]


def test_an_invoke_model_prefix_routes_to_the_invoke_path(server_url, registry_server) -> None:
    """The `bedrock/invoke/` prefix picks InvokeModel over Converse: same endpoint host,
    the `/invoke` route, an `anthropic_version` field, and a `max_tokens` the gateway
    invents when the client names none (LiteLLM 1.113.2)."""
    provider = {
        **BEDROCK,
        "model": "bedrock/invoke/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
    }
    chat(server_url, provider)
    assert upstream_path(registry_server, "invoke").endswith(
        "/model/us.anthropic.claude-3-5-sonnet-20240620-v1:0/invoke"
    )
    body = upstream(registry_server, "invoke")
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert body["max_tokens"] == 4096


def test_store_and_prompt_cache_key_are_refused_and_can_be_dropped(
    server_url, registry_server
) -> None:
    """Converse takes neither OpenAI's `store` nor its `prompt_cache_key`: with
    `drop_params` off the gateway refuses in place, none of the request leaving; named in
    `additional_drop_params` they stay behind and the call goes out (LiteLLM 1.113.2, and
    identical on the 1.108 LTS line)."""
    for kwargs in ({"store": False}, {"prompt_cache_key": "cache-k1"}):
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            chat(server_url, BEDROCK, **kwargs)
        assert next(iter(kwargs)) in str(raised.value)
        assert registry_server.requests() == []
    chat(
        server_url,
        BEDROCK,
        store=False,
        prompt_cache_key="cache-k1",
        additional_drop_params=["store", "prompt_cache_key"],
    )
    body = upstream(registry_server, "converse")
    assert "store" not in body
    assert "prompt_cache_key" not in body


def test_the_responses_route_drops_store_but_keeps_the_cache_key_refusal(
    server_url, registry_server
) -> None:
    """On the Responses route the Converse adapter silently leaves `store` behind — no
    refusal, no field, no word to the caller — while `prompt_cache_key` keeps its
    refusal (LiteLLM 1.113.2, and identical on the 1.108 LTS line)."""
    litellm.responses(timeout=30, input="hi", store=False, **args(BEDROCK, server_url))
    assert "store" not in upstream(registry_server, "converse")
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.responses(
            timeout=30, input="hi", prompt_cache_key="cache-k1", **args(BEDROCK, server_url)
        )
    assert "prompt_cache_key" in str(raised.value)


def test_a_rate_limit_fault_is_a_rate_limit_error(server_url, registry_server) -> None:
    messages = [{"role": "user", "content": 'hi [[stuntllm:{"fault": "429", "tag": "rl"}]]'}]
    with pytest.raises(litellm.RateLimitError):
        chat(server_url, BEDROCK, messages=messages)


def test_converse_drops_a_clearing_edit_and_sends_compaction_with_its_beta(
    server_url, registry_server
) -> None:
    """Context editing does not reach Converse through the gateway, which says nothing of it
    (LiteLLM 1.108.21 and 1.113.2)."""
    clear = {"edits": [{"type": "clear_tool_uses_20250919"}]}
    chat(server_url, BEDROCK, context_management=clear)
    assert "additionalModelRequestFields" not in upstream(registry_server, "converse")
    compact = {"edits": [{"type": "compact_20260112"}]}
    chat(server_url, BEDROCK, context_management=compact)
    assert upstream(registry_server, "converse")["additionalModelRequestFields"] == {
        "context_management": compact,
        "anthropic_beta": ["compact-2026-01-12"],
    }
