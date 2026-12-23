"""The spec sweep: every legal field of the vendor schemas, one at a time, through LiteLLM.

The compatibility suite pins the paths a gateway client walks; this walks the rest. For
each field a client might set — from each provider's own request schema — it asks what
this LiteLLM version actually puts on the wire, and classifies the answer:

- mapped        — the field arrives under a vendor name with the value set.
- mapped-wrong  — the field arrives with the wrong name, value or shape: a translation
                  bug, pin material, the sweep's prize.
- dropped       — the call succeeds but the field leaves no trace upstream: LiteLLM kept
                  it (a parameter it reserves for itself, a mode it cannot represent).
- refused       — the mock refuses the body in the vendor's words, naming the field:
                  LiteLLM passed it through untranslated (its documented design), so the
                  gateway must filter such parameters itself.
- client-reject — LiteLLM refuses the parameter before anything is sent.

Rows here are findings, not assertions: `mapped-wrong` fails nothing, it is read. Run one
LiteLLM version at a time, the same way the matrix does:

    uv run --with "litellm==1.113.2" python tools/spec_sweep.py --out sweep-report.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

try:
    import litellm
except ModuleNotFoundError as error:
    advice = (
        "litellm is not installed here; give the sweep its own environment:\n"
        "  uv run --with 'litellm==<version>' python tools/spec_sweep.py"
    )
    raise SystemExit(advice) from error

from stuntllm.testing import running
from stuntllm.tests.litellm_compat import ANTHROPIC, BEDROCK, GEMINI, OPENAI, args

PATH_PART = {
    "openai": "chat/completions",
    "anthropic": "messages",
    "gemini": "generateContent",
    "bedrock": "converse",
    "openai_responses": "responses",
}

PROVIDERS = {
    "openai": OPENAI,
    "anthropic": ANTHROPIC,
    "gemini": GEMINI,
    "bedrock": BEDROCK,
    "openai_responses": OPENAI,
}

Row = tuple[str, Any, tuple[str, ...], Any]
"""A sweep row: the field, the value to set, the vendor paths a translation may use, and
the value those paths should hold (`None`: the value itself)."""


def gem(*names: str) -> tuple[str, ...]:
    """A `generationConfig` member's camelCase and snake_case paths — proto3 JSON takes
    both spellings, LiteLLM sends the snake one."""
    return tuple(f"generationConfig.{name}" for name in names) + names


SWEEP: dict[str, list[Row]] = {
    "openai": [
        ("frequency_penalty", 0.5, ("frequency_penalty",), None),
        ("logit_bias", {"50256": -100}, ("logit_bias",), None),
        ("logprobs", True, ("logprobs",), None),
        ("max_completion_tokens", 50, ("max_completion_tokens", "max_tokens"), None),
        ("metadata", {"customer": "u1"}, ("metadata",), None),
        ("modalities", ["text"], ("modalities",), None),
        ("n", 2, ("n",), None),
        ("parallel_tool_calls", False, ("parallel_tool_calls",), None),
        ("prediction", {"type": "content", "content": "hi"}, ("prediction",), None),
        ("presence_penalty", 0.5, ("presence_penalty",), None),
        ("prompt_cache_key", "sweep-cache", ("prompt_cache_key",), None),
        ("reasoning_effort", "low", ("reasoning_effort",), None),
        ("response_format", {"type": "json_object"}, ("response_format",), None),
        ("safety_identifier", "sweep-1", ("safety_identifier",), None),
        ("seed", 42, ("seed",), None),
        ("service_tier", "auto", ("service_tier",), None),
        ("stop", ["END"], ("stop",), None),
        ("store", False, ("store",), None),
        ("temperature", 0.5, ("temperature",), None),
        ("top_logprobs", 3, ("top_logprobs",), None),
        ("top_p", 0.9, ("top_p",), None),
        ("user", "sweep-user", ("user",), None),
        ("verbosity", "low", ("verbosity",), None),
        ("web_search_options", {"search_context_size": "low"}, ("web_search_options",), None),
    ],
    # LiteLLM's Responses API (`litellm.responses`), against `specs/openai_responses.py`.
    "openai_responses": [
        ("background", False, ("background",), None),
        ("include", ["reasoning.encrypted_content"], ("include",), None),
        ("instructions", "be brief", ("instructions",), None),
        ("max_output_tokens", 50, ("max_output_tokens",), None),
        ("max_tool_calls", 2, ("max_tool_calls",), None),
        ("metadata", {"customer": "u1"}, ("metadata",), None),
        ("parallel_tool_calls", False, ("parallel_tool_calls",), None),
        ("previous_response_id", "resp_1", ("previous_response_id",), None),
        ("prompt_cache_key", "sweep-cache", ("prompt_cache_key",), None),
        ("reasoning", {"effort": "low"}, ("reasoning.effort",), None),
        ("safety_identifier", "sweep-1", ("safety_identifier",), None),
        ("service_tier", "auto", ("service_tier",), None),
        ("store", False, ("store",), None),
        ("temperature", 0.5, ("temperature",), None),
        ("text", {"format": {"type": "json_object"}}, ("text.format",), None),
        ("tool_choice", "auto", ("tool_choice",), None),
        ("top_logprobs", 3, ("top_logprobs",), None),
        ("top_p", 0.9, ("top_p",), None),
        ("truncation", "auto", ("truncation",), None),
        ("user", "sweep-user", ("user",), None),
    ],
    "anthropic": [
        ("max_completion_tokens", 50, ("max_tokens",), None),
        ("metadata", {"user_id": "sweep-user"}, ("metadata.user_id",), "sweep-user"),
        ("response_format", {"type": "json_object"}, ("response_format",), None),
        ("service_tier", "auto", ("service_tier",), None),
        ("stop", ["END"], ("stop_sequences",), None),
        ("temperature", 0.5, ("temperature",), None),
        ("top_k", 5, ("top_k",), None),
        ("top_p", 0.9, ("top_p",), None),
    ],
    "gemini": [
        ("frequency_penalty", 0.5, gem("frequencyPenalty", "frequency_penalty"), None),
        ("logprobs", True, gem("responseLogprobs", "response_logprobs"), None),
        ("max_completion_tokens", 50, gem("maxOutputTokens", "max_output_tokens"), None),
        ("max_tokens", 50, gem("maxOutputTokens", "max_output_tokens"), None),
        ("n", 2, gem("candidateCount", "candidate_count"), None),
        ("presence_penalty", 0.5, gem("presencePenalty", "presence_penalty"), None),
        (
            "response_format",
            {"type": "json_object"},
            gem("responseMimeType", "response_mime_type"),
            "application/json",
        ),
        ("seed", 42, gem("seed"), None),
        ("stop", ["END"], gem("stopSequences", "stop_sequences"), None),
        ("temperature", 0.5, gem("temperature"), None),
        ("top_k", 5, gem("topK", "top_k"), None),
        ("top_logprobs", 3, gem("logprobs"), None),
        ("top_p", 0.9, gem("topP", "top_p"), None),
    ],
    "bedrock": [
        ("logprobs", True, ("logprobs",), None),
        ("max_completion_tokens", 50, ("inferenceConfig.maxTokens",), None),
        ("max_tokens", 50, ("inferenceConfig.maxTokens",), None),
        ("n", 2, ("n",), None),
        ("response_format", {"type": "json_object"}, ("response_format",), None),
        ("seed", 42, ("seed",), None),
        ("stop", ["END"], ("inferenceConfig.stopSequences",), None),
        ("temperature", 0.5, ("inferenceConfig.temperature",), None),
        ("top_k", 5, ("additionalModelRequestFields", "inferenceConfig.topK"), None),
        ("top_p", 0.9, ("inferenceConfig.topP",), None),
    ],
}


def dig(body: dict[str, Any], path: str) -> Any:
    """A dotted path's value, or None when absent."""
    node: Any = body
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def same(actual: Any, expected: Any) -> bool:
    """Equal, allowing the list-vs-scalar wrap (`stop: "END"` becomes `["END"]`)."""
    return actual == expected or (isinstance(actual, list) and actual == [expected])


def sweep_one(mock: Any, pname: str, row: Row) -> tuple[str, str]:
    field, value, paths, expected = row
    mock.reset()
    kw = args(PROVIDERS[pname], mock.url)
    if pname == "openai_responses":
        call, kw["input"] = litellm.responses, "hi"
    else:
        call, kw["messages"] = litellm.completion, [{"role": "user", "content": "hi"}]
    kw[field] = value
    try:
        call(timeout=30, num_retries=0, **kw)
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, litellm.UnsupportedParamsError):
            return "client-reject", text[:200]
        named = field in str(exc) or field.replace("_", "") in str(exc)
        return ("refused" if named else "client-reject"), text[:200]
    entry = [e for e in mock.requests() if PATH_PART[pname] in e["path"]][-1]
    body = entry["body"]
    if isinstance(body, str):
        body = json.loads(body)
    for path in paths:
        actual = dig(body, path)
        if actual is None:
            continue
        want = value.get(path.rsplit(".", 1)[-1], expected) if isinstance(value, dict) else expected
        if isinstance(actual, dict) and field in actual:
            return "mapped", f"{path}={actual!r}"
        if same(actual, value if want is None else want) or same(actual, want):
            return "mapped", f"{path}={actual!r}"
        return "mapped-wrong", f"{path}={actual!r}, set {field}={value!r}"
    if any(field in key for key in body):
        landed = {k: v for k, v in body.items() if field in k}
        return "mapped-wrong", f"landed as {landed!r}, expected under {paths}"
    return "dropped", "no trace upstream"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="sweep-report.json", help="where the JSON report goes")
    parsed = parser.parse_args()

    mock = running(log_capacity=10_000)
    report: dict[str, list[dict[str, str]]] = {}
    try:
        for pname, rows in SWEEP.items():
            report[pname] = []
            for row in rows:
                outcome, detail = sweep_one(mock, pname, row)
                report[pname].append(
                    {
                        "field": row[0],
                        "value": json.dumps(row[1]),
                        "outcome": outcome,
                        "detail": detail,
                    }
                )
                print(f"{pname:9s} {row[0]:22s} {outcome:13s} {detail}")
    finally:
        mock.stop()

    print("\n=== summary ===")
    for outcome in ("mapped-wrong", "refused", "dropped", "client-reject", "mapped"):
        hits = [(p, r) for p, rows in report.items() for r in rows if r["outcome"] == outcome]
        print(f"\n{outcome}: {len(hits)}")
        for pname, row in hits:
            if outcome != "mapped":
                print(f"  {pname:9s} {row['field']:22s} {row['detail']}")

    with open(parsed.out, "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"\nreport: {os.path.abspath(parsed.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
