"""The OpenAI Embeddings request, as the API reference and OpenAI's OpenAPI file define it.

A name that is no field is refused, as on Chat Completions.
"""

from __future__ import annotations

from stuntllm.specs import Node, array, integer, mapping, string

UNKNOWN = "Unrecognized request argument supplied: {name}"
MISSING = "Missing required parameter: '{where}'."

TOKENS = array(integer())
"""One input, already tokenized."""

_FIELDS: dict[str, Node] = {
    "input": Node(either=(string(), array(string()), TOKENS, array(TOKENS))),
    "model": string(),
    "encoding_format": string(enum=("float", "base64")),
    "dimensions": integer(minimum=1),
    "user": string(),
}


def _request(required: tuple[str, ...]) -> Node:
    return mapping(_FIELDS, required=required, unknown=UNKNOWN, missing=MISSING).at("")


REQUEST: Node = _request(("model", "input"))
AZURE_REQUEST: Node = _request(("input",))
"""Azure's: the deployment in the path names the model."""


def validate(body: object) -> list[str]:
    """Every way the request fails the reference: an empty list is a request OpenAI takes."""
    return REQUEST.check(body)


def validate_azure(body: object) -> list[str]:
    """`validate`, on an Azure deployment."""
    return AZURE_REQUEST.check(body)
