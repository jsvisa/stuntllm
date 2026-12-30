"""The tables of a configuration that declare providers, read and checked.

A configuration file names a vendor in a `[providers.NAME]` table: the prefix of the label it
is reached under, the protocols it serves, and a table per model it knows. A `[usage]` table
says what a request with no directive is answered with, at the file's top level, under a
provider and under a model.

Every value is checked where it is given, and a problem names its key where it sits, as the
rest of the file's keys are named: `[providers.bedrock].prefix: expected text, got 1`. A key
no table knows is refused, never ignored, and so is a rule pack or a protocol nothing serves.
A model's flags start from LiteLLM's map only when `[model_map]` names its file and the
model's table names an entry of it; a flag the table sets itself wins.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stuntllm.vendors.model_map import ModelMap
from stuntllm.vendors.models import (
    Flag,
    Model,
    Provider,
    TableError,
    UsageRule,
)
from stuntllm.vendors.rules import PACKS

PROVIDER_KEYS = ("prefix", "protocols", "unknown_models", "models", "usage")
"""The keys a `[providers.NAME]` table takes."""

MODEL_KEYS = ("aliases", "protocols", "rules", "map", "usage")
"""The keys a model's table takes besides its flags."""

FLAG_KEYS = ("reasoning_effort", "max_input_tokens", "max_output_tokens", "thinking_budget")
"""A model's flags that are not a `supports_*` switch."""

USAGE_KEYS = ("output", "reasoning_share", "shaped")
"""The keys a `[usage]` table takes."""

ANSWER_UNKNOWN = "answer"
"""What `unknown_models` says: a model the provider does not list is answered anyway."""

CONTROL_SEGMENT = "stuntllm"
"""The first segment of the control endpoints' path, which no provider's prefix may be."""


def unknown_keys(found: set[str]) -> str:
    """How a key no table knows is named: one, or several."""
    listed = ", ".join(repr(key) for key in sorted(found, key=str))
    return f"unknown key {listed}" if len(found) == 1 else f"unknown keys {listed}"


def _table(raw: object, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise TableError(f"{where}: expected a table, got {raw!r}")
    return raw


def _text(value: object, where: str, key: str) -> str:
    if not isinstance(value, str):
        raise TableError(f"{where}: {key}: expected text, got {value!r}")
    return value


def _whole(value: object, where: str, key: str, *, least: int = 0) -> int:
    # In Python a bool is an int: in TOML it is not a number.
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        floor = f"{least} or more" if least else "0 or more"
        raise TableError(f"{where}: {key}: expected a whole number, {floor}, got {value!r}")
    return value


def _strings(value: object, where: str, key: str, *, empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not empty):
        raise TableError(f"{where}: {key}: expected a list of text, got {value!r}")
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise TableError(f"{where}: {key}: expected text in the list, got {item!r}")
    if len(set(value)) != len(value):
        raise TableError(f"{where}: {key}: a name is listed twice")
    return tuple(value)


def parse_usage(raw: object, where: str = "[usage]") -> UsageRule:
    """A `[usage]` table: at the file's top level, under a provider or under a model."""
    table = _table(raw, where)
    if unknown := set(table) - set(USAGE_KEYS):
        raise TableError(f"{where}: {unknown_keys(unknown)}")
    return UsageRule(
        output=None if "output" not in table else _whole(table["output"], where, "output"),
        reasoning_share=(
            None if "reasoning_share" not in table else _share(table["reasoning_share"], where)
        ),
        shaped=None if "shaped" not in table else _switch(table["shaped"], where, "shaped"),
    )


def _switch(value: object, where: str, key: str) -> bool:
    if not isinstance(value, bool):
        raise TableError(f"{where}: {key}: expected true or false, got {value!r}")
    return value


def _share(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise TableError(f"{where}: reasoning_share: expected a number from 0 to 1, got {value!r}")
    return float(value)


def parse_model_map(raw: object, where: str = "[model_map]") -> ModelMap | None:
    """A `[model_map]` table: the file LiteLLM's map is read from. None names none."""
    table = _table(raw, where)
    if unknown := set(table) - {"litellm"}:
        raise TableError(f"{where}: {unknown_keys(unknown)}")
    if "litellm" not in table:
        return None
    path = _text(table["litellm"], where, "litellm")
    try:
        return ModelMap.load(path)
    except TableError as error:
        raise TableError(f"{where}: litellm: {error.problem}") from None


def parse_providers(
    raw: object, model_map: ModelMap | None, path: str = "providers"
) -> tuple[Provider, ...]:
    """Every `[providers.NAME]` table, each under its own name. Two providers may not share
    a prefix."""
    table = _table(raw, f"[{path}]")
    providers = tuple(
        _provider(name, own, model_map, f"{path}.{name}") for name, own in table.items()
    )
    seen: dict[str, str] = {}
    for provider in providers:
        if provider.prefix in seen:
            raise TableError(
                f"[{path}.{provider.name}]: prefix: {provider.prefix!r} is already the prefix "
                f"of {seen[provider.prefix]!r}"
            )
        seen[provider.prefix] = provider.name
    return providers


def _provider(name: object, raw: object, model_map: ModelMap | None, path: str) -> Provider:
    where = f"[{path}]"
    if not isinstance(name, str) or not name.strip():
        raise TableError(f"{where}: a provider is named by text")
    table = _table(raw, where)
    if unknown := set(table) - set(PROVIDER_KEYS):
        raise TableError(f"{where}: {unknown_keys(unknown)}")
    if "prefix" not in table:
        raise TableError(f"{where}: prefix: Field required")
    if "protocols" not in table:
        raise TableError(f"{where}: protocols: Field required")
    unknown_models = table.get("unknown_models")
    if unknown_models is not None and unknown_models != ANSWER_UNKNOWN:
        raise TableError(
            f"{where}: unknown_models: expected {ANSWER_UNKNOWN!r}, got {unknown_models!r}"
        )
    return Provider(
        name=name,
        prefix=_prefix(table["prefix"], where),
        protocols=_strings(table["protocols"], where, "protocols"),
        models=_models(table.get("models", {}), model_map, f"{path}.models"),
        unknown_models=unknown_models == ANSWER_UNKNOWN,
        usage=_optional_usage(table, f"{path}.usage"),
    )


def _prefix(value: object, where: str) -> str:
    prefix = _text(value, where, "prefix")
    split = prefix.split("/")
    segments = tuple(segment for segment in split if segment)
    if not segments or len(segments) != len(split):
        raise TableError(
            f"{where}: prefix: expected the label's leading segments, such as 'bedrock' or "
            f"'team/bedrock', got {prefix!r}"
        )
    for segment in segments:
        if segment == CONTROL_SEGMENT or segment.startswith(f"{CONTROL_SEGMENT}="):
            raise TableError(
                f"{where}: prefix: {segment!r} is the control endpoints' own, and a directive's"
            )
    return "/".join(segments)


def _models(raw: object, model_map: ModelMap | None, path: str) -> tuple[Model, ...]:
    """A provider's models, each a table under the id the wire carries."""
    table = _table(raw, f"[{path}]")
    models = tuple(
        _model(identifier, own, model_map, f'{path}."{identifier}"')
        for identifier, own in table.items()
    )
    seen: dict[str, str] = {}
    for model in models:
        for name in (model.id, *model.aliases):
            if name in seen and seen[name] != model.id:
                raise TableError(
                    f'[{path}."{model.id}"]: {name!r} already names the model {seen[name]!r}'
                )
            seen[name] = model.id
    return models


def _model(identifier: object, raw: object, model_map: ModelMap | None, path: str) -> Model:
    where = f"[{path}]"
    if not isinstance(identifier, str) or not identifier.strip():
        raise TableError(f"{where}: a model is named by the id the wire carries")
    table = _table(raw, where)
    if unknown := {key for key in table if not _is_flag(key)} - set(MODEL_KEYS):
        raise TableError(f"{where}: {unknown_keys(unknown)}")
    listed = table.get("rules", [])
    if not isinstance(listed, list):
        raise TableError(f"{where}: rules: expected a list of text, got {listed!r}")
    for pack in listed:
        if not isinstance(pack, str) or pack not in PACKS:
            known = ", ".join(repr(name) for name in PACKS)
            raise TableError(
                f"{where}: rules: no rule pack is named {pack!r} (the packs are {known})"
            )
    if "gemini-thinking" in listed and "thinking_budget" not in table:
        raise TableError(
            f"{where}: thinking_budget: Field required, it is the range gemini-thinking checks"
        )
    flags: dict[str, Flag] = {}
    if "map" in table:
        entry = _text(table["map"], where, "map")
        if model_map is None:
            raise TableError(
                f"{where}: map: names an entry, but no [model_map] names the model map's file"
            )
        flags.update(model_map.flags_of(entry, where))
    for key in table:
        if _is_flag(key):
            flags[key] = _flag(key, table[key], where)
    return Model(
        id=identifier,
        aliases=_strings(table.get("aliases", []), where, "aliases", empty=True),
        protocols=_strings(table.get("protocols", []), where, "protocols", empty=True),
        rules=tuple(listed),
        flags=flags,
        usage=_optional_usage(table, f"{path}.usage"),
    )


def _optional_usage(table: Mapping[str, Any], path: str) -> UsageRule | None:
    """The `[usage]` table under a provider or a model, when there is one."""
    usage = table.get("usage")
    return None if usage is None else parse_usage(usage, f"[{path}]")


def _is_flag(key: object) -> bool:
    return key in FLAG_KEYS or (isinstance(key, str) and key.startswith("supports_"))


def _flag(key: str, value: object, where: str) -> Flag:
    """One flag of a model's table, checked to be what its name takes."""
    if key.startswith("supports_"):
        if not isinstance(value, bool):
            raise TableError(f"{where}: {key}: expected true or false, got {value!r}")
        return value
    if key == "reasoning_effort":
        return _strings(value, where, key)
    if key in ("max_input_tokens", "max_output_tokens"):
        return _whole(value, where, key, least=1)
    assert key == "thinking_budget"
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or not 0 <= value[0] <= value[1]
    ):
        raise TableError(
            f"{where}: thinking_budget: expected the budget's range, [least, most], got {value!r}"
        )
    return (value[0], value[1])
