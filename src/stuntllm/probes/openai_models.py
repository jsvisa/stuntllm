"""The probes of OpenAI's model list, which a client is apt to ask for first. The model to
retrieve is the one the check was given."""

from __future__ import annotations

from stuntllm.probes import Answer, Expectation, Level, Probe
from stuntllm.probes.openai_chat import OK, _is_error, _refused

PROTOCOL = "openai_models"
LIST = "/v1/models"
ONE = "/v1/models/{model}"


def _is_list(answer: Answer) -> bool:
    from openai.types import Model

    for one in answer.body["data"]:
        Model.model_validate(one)
    return bool(answer.body["object"] == "list" and answer.body["data"])


def _is_model(answer: Answer) -> bool:
    from openai.types import Model

    Model.model_validate(answer.body)
    return bool(answer.body["object"] == "model")


PROBES: tuple[Probe, ...] = (
    Probe("reachable", PROTOCOL, Level.REACHABLE, LIST, {}, (OK,), method="GET"),
    Probe(
        "list",
        PROTOCOL,
        Level.SHAPE,
        LIST,
        {},
        (OK, Expectation("the body is a list of models as the openai SDK models them", _is_list)),
        method="GET",
    ),
    Probe(
        "retrieve",
        PROTOCOL,
        Level.SHAPE,
        ONE,
        {},
        (OK, Expectation("the body is the model, as the openai SDK models it", _is_model)),
        method="GET",
        optional=True,
    ),
    Probe(
        "unknown_model",
        PROTOCOL,
        Level.ERRORS,
        "/v1/models/stuntllm-no-such-model",
        {},
        (
            *_refused(404),
            Expectation("the error names what is wrong", _is_error),
        ),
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
