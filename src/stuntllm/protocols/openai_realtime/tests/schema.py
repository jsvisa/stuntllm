"""An event of the Realtime API, checked against the openai SDK's models of the server events.

The SDK reads what it receives with its models unchecked: any object goes, and a field the model
does not name is kept as an extra attribute. So an event the SDK parses may still be a wrong one.
Here an event has to be valid under the model its `type` names, and it may carry only the fields
that model names, at every depth.

A field whose type is a union, as the `item` of an event, is checked against the member of the
union that takes its value; the SDK's own unchecked reading takes the first member. The `session`
of a session event is typed by the SDK with its request models, which name no `id`, so it is
checked against the SDK's model of a session as a server returns one.
"""

from __future__ import annotations

import types
import typing
from typing import Any

import pydantic
from openai._models import BaseModel as Model
from openai._models import construct_type_unchecked
from openai.types.realtime import RealtimeServerEvent, RealtimeSessionCreateResponse

EVENTS: dict[str, type[Model]] = {
    name: cls
    for cls in typing.get_args(typing.get_args(RealtimeServerEvent)[0])
    if isinstance(cls, type) and issubclass(cls, pydantic.BaseModel)
    for name in typing.get_args(cls.model_fields["type"].annotation)
}
"""The SDK's model of each server event, by the event's `type`."""

SESSION_EVENTS = ("session.created", "session.updated")


def problems_of(event: dict[str, Any]) -> list[str]:
    """What is wrong with `event` as the SDK's models see it; nothing when it is right."""
    cls = EVENTS.get(event["type"])
    if cls is None:
        return [f"{event['type']!r} is not a server event the SDK names"]
    try:
        cls.model_validate(event)
    except pydantic.ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
    problems: list[str] = []
    name = event["type"]
    kept = construct_type_unchecked(value=event, type_=cls)
    if name in SESSION_EVENTS:
        session = RealtimeSessionCreateResponse.model_validate(event["session"])
        _walk(session, event["session"], type(session), f"{name}.session", problems)
        _walk(kept, event, cls, name, problems, skip="session")
    else:
        _walk(kept, event, cls, name, problems)
    return problems


def _walk(
    model: Any, raw: Any, annotation: Any, path: str, problems: list[str], skip: str = ""
) -> None:
    """Compare what the SDK kept of `raw` with `raw` itself, level by level. The field `skip`
    names is left to the caller."""
    if isinstance(raw, dict):
        member = _picked(annotation, raw)
        if member is not None:
            model = member
        if not isinstance(model, Model):
            if isinstance(annotation, type) and issubclass(annotation, Model):
                problems.append(f"{path}: the SDK keeps no model of this object")
            # Anything else is a free object, such as metadata: no fields are named for it.
            return
        fields = type(model).model_fields
        problems.extend(
            f"{path}.{key}: not a field of {type(model).__name__}"
            for key in raw
            if key not in fields and key != skip
        )
        problems.extend(
            f"{path}.{name}: required by {type(model).__name__}"
            for name, field in fields.items()
            if field.is_required() and name not in raw and name != skip
        )
        for key in sorted((raw.keys() & fields.keys()) - {skip}):
            _walk(
                getattr(model, key),
                raw[key],
                fields[key].annotation,
                f"{path}.{key}",
                problems,
            )
    elif isinstance(raw, list):
        if not isinstance(model, (list, tuple)):
            problems.append(f"{path}: the SDK keeps no list of this")
            return
        inner = typing.get_args(_bare(annotation))[0] if _bare(annotation) is not None else None
        for index, (kept, item) in enumerate(zip(model, raw, strict=True)):
            _walk(kept, item, inner, f"{path}[{index}]", problems)


def _bare(annotation: Any) -> Any:
    """A `list[...]` annotation, through `Optional` and `Annotated`; None when it is none."""
    origin = typing.get_origin(annotation)
    if origin in (types.UnionType, typing.Union, typing.Annotated):
        for arg in typing.get_args(annotation):
            found = _bare(arg)
            if found is not None:
                return found
        return None
    return annotation if origin is list else None


def _picked(annotation: Any, raw: dict[str, Any]) -> Model | None:
    """Of a field typed as a union of models, the member that takes `raw`, checked and built
    from it; among those with the most fields in common, the first. None when the field is no
    such union or no member takes the value."""
    args = typing.get_args(annotation)
    if len(args) == 2 and typing.get_origin(args[0]) is typing.Union:
        args = typing.get_args(args[0])
    classes = [
        arg
        for arg in args
        if isinstance(arg, type) and issubclass(arg, Model) and arg is not types.NoneType
    ]
    if len(classes) < 2:
        return None
    overlap = [len(raw.keys() & cls.model_fields.keys()) for cls in classes]
    for cls, shared in zip(classes, overlap, strict=True):
        if shared == max(overlap):
            try:
                return cls.model_validate(raw)
            except pydantic.ValidationError:
                continue  # Another member of the union may be the one.
    return None
