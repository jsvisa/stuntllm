"""Amazon Nova Canvas through InvokeModel: `amazon.nova-canvas-v1:0`.

A request names a task; the answer carries the images as objects holding base64, one per image
asked for, beside an `error` that is null when all went well. The mock answers every task with
its fixed picture, as many times as the request's `numberOfImages` asks for.
"""

from __future__ import annotations

from typing import Any

from stuntllm.core.plan import ResponsePlan
from stuntllm.protocols.bedrock_images import shared

describe = shared.describe


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    return {
        "images": [shared.carried(shared.picture(), "object")] * shared.count_of(plan),
        "error": None,
    }
