"""Amazon Titan Image Generator through InvokeModel: `amazon.titan-image-generator-v1` and `v2`.

A request names a task; the answer carries the images as base64 strings, one per image asked
for. The mock answers every task with its fixed picture, as many times as the request's
`numberOfImages` asks for.
"""

from __future__ import annotations

from typing import Any

from stuntllm.core.plan import ResponsePlan
from stuntllm.protocols.bedrock_images import shared

describe = shared.describe


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    return {"images": [shared.carried(shared.picture(), "base64")] * shared.count_of(plan)}
