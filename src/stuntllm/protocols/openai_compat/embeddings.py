"""Embeddings bodies, built from a response plan."""

from __future__ import annotations

import base64
import struct
from typing import Any

from stuntllm.core.plan import ResponsePlan
from stuntllm.core.response import Response
from stuntllm.protocols.base import json_response
from stuntllm.protocols.openai_compat.request import EmbeddingsRequest

GOLDEN = 0.6180339887498949


def vector(index: int, dimensions: int) -> list[float]:
    """A fixed vector for input `index`: reproducible, different for each input and position."""
    return [
        round(((index + 1) * (position + 1) * GOLDEN) % 1.0 - 0.5, 6)
        for position in range(dimensions)
    ]


def encode_vector(values: list[float], encoding_format: str) -> Any:
    """A vector as the request's `encoding_format` asks for it: floats or base64 of float32s."""
    if encoding_format == "base64":
        packed = struct.pack(f"<{len(values)}f", *values)
        return base64.b64encode(packed).decode()
    return values


def usage_of(plan: ResponsePlan) -> dict[str, Any]:
    return {
        "prompt_tokens": plan.usage.input_tokens,
        "total_tokens": plan.usage.input_tokens,
    }


def embedding_response(plan: ResponsePlan) -> Response:
    """An `list` of embeddings, one per input, in the request's encoding."""
    request = plan.request
    if not isinstance(request, EmbeddingsRequest):
        raise TypeError("an embeddings answer needs an embeddings request")
    data = [
        {
            "object": "embedding",
            "index": index,
            "embedding": encode_vector(vector(index, request.dimensions), request.encoding_format),
        }
        for index in range(request.inputs)
    ]
    body = {
        "object": "list",
        "data": data,
        "model": request.model,
        "usage": usage_of(plan),
    }
    return json_response(body)
