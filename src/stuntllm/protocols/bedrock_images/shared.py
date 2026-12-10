"""What the image models of InvokeModel share: a task, and how many images it asks for."""

from __future__ import annotations

import base64
from typing import Annotated, Any

from pydantic import Field

from stuntllm.core.directives import strings_of
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.transports.samples import Sample, image


class ImageRequest(RequestDescription):
    """An image request: its task, and how many images it asks for."""

    task: str = "TEXT_IMAGE"
    count: Annotated[int, Field(ge=0)] = 0
    """`numberOfImages` from the request; 0 when it gave none."""


def describe(protocol: str, operation: str, model: str, body: dict[str, Any]) -> ImageRequest:
    """An image request of any task. A marker may sit in the prompt or in the last text."""
    config = body.get("imageGenerationConfig")
    settings = config if isinstance(config, dict) else {}
    number = settings.get("numberOfImages")
    task = body.get("taskType")
    prompt = body.get("textToImageParams")
    return ImageRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        task=task if isinstance(task, str) else "TEXT_IMAGE",
        count=_count(number),
        # The prompt of the task, when there is one, is where a test puts its marker; any
        # other text of the body comes next.
        body_markers=_markers_of(prompt if isinstance(prompt, dict) else None, body),
    )


def _count(number: object) -> int:
    return number if isinstance(number, int) and not isinstance(number, bool) and number > 0 else 0


def _markers_of(*places: object) -> tuple[Any, ...]:
    return tuple(place for place in places if any(strings_of(place)))


def count_of(plan: ResponsePlan) -> int:
    """How many images the answer carries: what the request asked for, else what the test set."""
    request = plan.request
    return (
        request.count
        if isinstance(request, ImageRequest) and request.count
        else (plan.usage.images or 1)
    )


def carried(sample: Sample, form: str) -> Any:
    """The fixed picture in the form an answer names it: base64, plain or in an object."""
    encoded = base64.b64encode(sample.data).decode()
    return {"bytesBase64Encoded": encoded} if form == "object" else encoded


def picture() -> Sample:
    return image("png")
