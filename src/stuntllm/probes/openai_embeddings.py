"""The probes of OpenAI Embeddings, read from OpenAI's API reference and the `openai` SDK's
model of the answer."""

from __future__ import annotations

from typing import Any

from stuntllm.probes import Answer, Expectation, Level, Probe
from stuntllm.probes.openai_chat import OK, _refused

PROTOCOL = "openai_embeddings"
ROUTE = "/v1/embeddings"

PLAIN = {"input": "The quick brown fox"}
SEVERAL = {"input": ["one", "two", "three"]}


def _is_list(answer: Answer) -> bool:
    from openai.types import CreateEmbeddingResponse

    CreateEmbeddingResponse.model_validate(answer.body)
    return bool(answer.body["object"] == "list")


def _vectors(count: int) -> Expectation:
    def holds(answer: Answer) -> bool:
        data = answer.body["data"]
        lengths = {len(one["embedding"]) for one in data}
        numbers = all(isinstance(x, int | float) for one in data for x in one["embedding"])
        in_order = [one["index"] for one in data] == list(range(count))
        return bool(in_order and numbers and len(lengths) == 1 and min(lengths) > 0)

    return Expectation(f"{count} vectors of one length, numbered in order", holds)


def _counts(answer: Answer) -> bool:
    usage = answer.body["usage"]
    return bool(usage["prompt_tokens"] > 0 and usage["total_tokens"] == usage["prompt_tokens"])


def _refusal(name: str, request: dict[str, Any]) -> Probe:
    return Probe(
        name,
        PROTOCOL,
        Level.ERRORS,
        ROUTE,
        request,
        _refused(400, 422),
        refused_by_vendor=True,
    )


SHAPE = (OK, Expectation("the body is a list of embeddings as the openai SDK models it", _is_list))

PROBES: tuple[Probe, ...] = (
    Probe("reachable", PROTOCOL, Level.REACHABLE, ROUTE, PLAIN, (OK,)),
    Probe("embeddings", PROTOCOL, Level.SHAPE, ROUTE, PLAIN, (*SHAPE, _vectors(1))),
    Probe("several_inputs", PROTOCOL, Level.SHAPE, ROUTE, SEVERAL, (*SHAPE, _vectors(3))),
    Probe(
        "usage",
        PROTOCOL,
        Level.USAGE,
        ROUTE,
        PLAIN,
        (OK, Expectation("usage counts the prompt's tokens, and totals them", _counts)),
    ),
    _refusal("unknown_parameter", {**PLAIN, "stuntllm_unknown_parameter": True}),
    _refusal("missing_input", {}),
    _refusal("wrong_type", {"input": {"text": "a"}}),
    Probe(
        "wrong_key",
        PROTOCOL,
        Level.ERRORS,
        ROUTE,
        PLAIN,
        _refused(401, 403),
        directive={"fault": "unauthorized"},
        wrong_key=True,
    ),
)
