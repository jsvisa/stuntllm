"""LiteLLM's Bedrock adapter against a mocked runtime endpoint: Converse, its stream, Invoke.

Pinned on LiteLLM 1.113.2. The endpoint override is `aws_bedrock_runtime_endpoint` (or the
`AWS_BEDROCK_RUNTIME_ENDPOINT` secret); boto3's own `AWS_ENDPOINT_URL` is not consulted,
which is why a plain environment redirect of the gateway lands on the real AWS instead.
"""

from __future__ import annotations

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
