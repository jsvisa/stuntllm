"""The probes of Anthropic's model list. The model to retrieve is the one the check was
given."""

from __future__ import annotations

from stuntllm.probes import Answer, Expectation, Level, Probe
from stuntllm.probes.anthropic_messages import OK, _refused

PROTOCOL = "anthropic_models"
LIST = "/v1/models"
ONE = "/v1/models/{model}"


def _is_list(answer: Answer) -> bool:
    from anthropic.types import ModelInfo

    data = answer.body["data"]
    for one in data:
        ModelInfo.model_validate(one)
    ends = (answer.body["first_id"], answer.body["last_id"])
    return bool(data) and ends == (data[0]["id"], data[-1]["id"])


def _is_model(answer: Answer) -> bool:
    from anthropic.types import ModelInfo

    ModelInfo.model_validate(answer.body)
    return bool(answer.body["type"] == "model")


PROBES: tuple[Probe, ...] = (
    Probe("reachable", PROTOCOL, Level.REACHABLE, LIST, {}, (OK,), method="GET"),
    Probe(
        "list",
        PROTOCOL,
        Level.SHAPE,
        LIST,
        {},
        (
            OK,
            Expectation("the body is a page of models, its ends named", _is_list),
            Expectation(
                "it says whether there are more",
                lambda answer: isinstance(answer.body["has_more"], bool),
            ),
        ),
        method="GET",
    ),
    Probe(
        "retrieve",
        PROTOCOL,
        Level.SHAPE,
        ONE,
        {},
        (OK, Expectation("the body is the model, as the anthropic SDK models it", _is_model)),
        method="GET",
        optional=True,
    ),
    Probe(
        "unknown_model",
        PROTOCOL,
        Level.ERRORS,
        "/v1/models/stuntllm-no-such-model",
        {},
        _refused(404),
        method="GET",
        refused_by_vendor=True,
    ),
    Probe(
        "wrong_key",
        PROTOCOL,
        Level.ERRORS,
        LIST,
        {},
        _refused(401, 403),
        directive={"fault": "unauthorized"},
        method="GET",
        wrong_key=True,
    ),
)
