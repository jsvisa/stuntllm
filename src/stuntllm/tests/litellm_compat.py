"""Shared steps for the LiteLLM compatibility suite: the gateway on the mock.

LiteLLM is an optional dependency, installed with `uv sync --group litellm`; without it
every test that imports this module skips. Each test pins, per provider, what LiteLLM sends
upstream — read back from the mock's request log — and what it hands the client. A pin is a
behavior observed on a named LiteLLM version; a test that starts failing says an upgrade
changed the gateway, and its comment says which side of the change is which.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
"""Keep the cost map local: these tests reach loopback only, and the fallback is the same map."""

litellm = pytest.importorskip("litellm")
"""The module, or a skip of every test in a file that imports this one."""


def configure() -> None:
    """One LiteLLM, as a gateway would run it: nothing dropped behind the client's back."""
    litellm.suppress_debug_info = True
    litellm.drop_params = False
    litellm.telemetry = False


def upstream(mock: Any, path_part: str) -> dict[str, Any]:
    """The body of the newest logged request whose path holds `path_part`."""
    return _entry(mock, path_part)["body"]


def upstream_path(mock: Any, path_part: str) -> str:
    """The path of the newest logged request whose path holds `path_part`."""
    return _entry(mock, path_part)["path"]


def _entry(mock: Any, path_part: str) -> dict[str, Any]:
    entries = [entry for entry in mock.requests() if path_part in entry["path"]]
    assert entries, f"no request reached the mock with {path_part!r} in its path"
    body = entries[-1]["body"]
    if isinstance(body, str):
        body = json.loads(body)
    assert isinstance(body, dict), f"the logged body of {path_part!r} is not a JSON object"
    return {"path": entries[-1]["path"], "body": body}


OPENAI = {"model": "openai/gpt-4o", "api_base": "{url}/v1", "api_key": "x"}
O_SERIES = {"model": "openai/o3-mini", "api_base": "{url}/v1", "api_key": "x"}
ANTHROPIC = {"model": "anthropic/claude-sonnet-4-5", "api_base": "{url}", "api_key": "x"}
GEMINI = {"model": "gemini/gemini-2.0-flash", "api_base": "{url}/v1beta", "api_key": "x"}
GEMINI_NO_VERSION = {"model": "gemini/gemini-2.0-flash", "api_base": "{url}", "api_key": "x"}
AZURE = {"model": "azure/gpt-4o", "api_base": "{url}", "api_key": "x"}
BEDROCK = {
    "model": "bedrock/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
    "aws_bedrock_runtime_endpoint": "{url}",
    "aws_region_name": "us-east-1",
    "aws_access_key_id": "AKIAFAKEFAKEFAKEFAKE",
    "aws_secret_access_key": "fake",
}
TITAN = {**BEDROCK, "model": "bedrock/amazon.titan-embed-text-v2:0"}
"""Each provider's arguments, with `{url}` where the mock's URL goes. Bedrock takes no
`api_key`: one given, LiteLLM stops signing SigV4 and the mock refuses the request."""


def args(provider: dict[str, Any], url: str, **over: Any) -> dict[str, Any]:
    """One call's arguments: the provider's, with the mock's URL filled in."""
    filled = {
        name: value.format(url=url) if isinstance(value, str) else value
        for name, value in provider.items()
    }
    filled.update(over)
    return filled


def chat(url: str, provider: dict[str, Any], **over: Any) -> Any:
    """One completion through LiteLLM, deterministic: no retries, no timeout drift."""
    filled = args(provider, url, **over)
    filled.setdefault("messages", [{"role": "user", "content": "hi"}])
    return litellm.completion(timeout=30, num_retries=0, **filled)
