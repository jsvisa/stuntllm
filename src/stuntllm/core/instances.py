"""A minimal instance of a JSON Schema: the least value the schema takes, the same every time.

This is what an answer whose shape the request forces is filled with: a forced tool call's
arguments, or a structured output's JSON. It is not a general solver. What it covers:

- `type`, alone or a list of them (the first that can be built), else read from the keywords;
- `properties` and `required`, only the required ones; `additionalProperties`;
- `const`, `enum`, and a `default` the schema takes;
- `anyOf` and `oneOf`, the first branch that can be built; `allOf`, merged keyword by keyword;
- a local `$ref` (`#`, `#/$defs/...`), recursion included: a schema is not built inside
  itself, so a recursive one ends in its `null`, optional or empty-array branch;
- `items`, `prefixItems`, `minItems`; `minLength`, `maxLength` and the common `format`s;
  `minimum`, `maximum`, the exclusive two and `multipleOf`.

Nothing is handed out unchecked: a value is kept only where `_Checker` says the schema takes
it. What the checker cannot judge (`pattern`, `not`, `if`, `contains`, `patternProperties`,
`propertyNames`, `dependentRequired`, `unevaluated*`, `$dynamicRef`, a `$ref` that leaves the
document) it does not vouch for, and there is then no instance, as there is none past a cap
on depth, work or size.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Final

from stuntllm.core import jsonio

BUILD_DEPTH: Final = 32
"""How deeply an instance's objects and arrays, and the references on the way, may nest."""
CHECK_DEPTH: Final = 100
"""The same for the walk that checks a value against its schema."""
STEPS: Final = 20_000
"""The most work one instance may take, building and checking together."""
ITEMS: Final = 100
"""The largest `minItems` that is honoured."""
CHARACTERS: Final = 10_000
"""The largest `minLength` that is honoured."""
SIZE: Final = 100_000
"""The largest instance, counted in the characters of its JSON."""

FORMATS: Final[Mapping[str, str]] = {
    "date-time": "2000-01-01T00:00:00Z",
    "date": "2000-01-01",
    "time": "00:00:00Z",
    "duration": "P1D",
    "email": "user@example.com",
    "idn-email": "user@example.com",
    "hostname": "example.com",
    "idn-hostname": "example.com",
    "uri": "https://example.com",
    "url": "https://example.com",
    "iri": "https://example.com",
    "uri-reference": "https://example.com",
    "iri-reference": "https://example.com",
    "uuid": "00000000-0000-4000-8000-000000000000",
    "ipv4": "192.0.2.1",
    "ipv6": "2001:db8::1",
}
"""A value for each `format` with one; a string of any other format is a plain string."""

UNJUDGED: Final = (
    "not",
    "if",
    "$dynamicRef",
    "$recursiveRef",
    "unevaluatedProperties",
    "unevaluatedItems",
)
"""Keywords that can turn any value down and are not evaluated here."""


class _Unbuildable(Exception):  # noqa: N818
    """This branch of the schema has no instance here; another may."""


class _OverBudget(Exception):  # noqa: N818
    """The schema asks for more work or size than a mock spends: no branch is tried further."""


class NoInstance(ValueError):  # noqa: N818
    """There is no instance this module can vouch for."""


def instance_of(schema: object) -> Any:
    """A minimal instance of `schema`, or `NoInstance`."""
    try:
        builder = _Builder(schema)
        value = builder.build(schema, 0, frozenset())
        if not builder.checker.takes(value, schema):
            raise NoInstance("no value was found that the schema takes")
        # A `const`, `enum` or `default` comes from the request as it is.
        _measure(value)
    except (_Unbuildable, _OverBudget, ArithmeticError, TypeError, ValueError) as error:
        raise NoInstance(str(error)) from None
    except RecursionError:
        raise NoInstance("the schema nests too deeply") from None
    return value


def _measure(value: object) -> None:
    """Refuse a value too large or too deep to send, or one that has no JSON."""
    found = [(value, 0)]
    size = 0
    while found:
        item, depth = found.pop()
        size += 1
        if isinstance(item, str):
            size += len(item)
        elif isinstance(item, dict):
            size += sum(len(key) for key in item)
            found.extend((one, depth + 1) for one in item.values())
        elif isinstance(item, list):
            found.extend((one, depth + 1) for one in item)
        elif isinstance(item, float) and not math.isfinite(item):
            raise _OverBudget("a number that JSON cannot write")
        if size > SIZE or depth > BUILD_DEPTH:
            raise _OverBudget("the instance is too large")
    # A lone surrogate or an endless integer has no wire form.
    jsonio.dumps(value).encode()


class _Budget:
    def __init__(self) -> None:
        self.left = STEPS

    def step(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise _OverBudget("the schema takes too much work")


def _resolve(root: object, ref: object) -> object:
    """What a local `$ref` points at."""
    if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
        raise _Unbuildable(f"only a local $ref is followed, not {ref!r}")
    target = root
    for part in ref[2:].split("/") if ref != "#" else ():
        name = part.replace("~1", "/").replace("~0", "~")
        if isinstance(target, Mapping) and name in target:
            target = target[name]
        elif isinstance(target, list) and name.isdigit() and int(name) < len(target):
            target = target[int(name)]
        else:
            raise _Unbuildable(f"$ref {ref!r} points at nothing")
    return target


class _Builder:
    """Proposes a value for a schema; `checker` says whether it stands."""

    def __init__(self, root: object) -> None:
        self.root = root
        self.budget = _Budget()
        self.checker = _Checker(root, self.budget)
        self.written = 0

    def build(self, schema: object, depth: int, refs: frozenset[str]) -> Any:
        self.budget.step()
        if depth > BUILD_DEPTH:
            raise _Unbuildable("the schema nests too deeply")
        if schema is True:
            return None
        if not isinstance(schema, Mapping):
            raise _Unbuildable("no value is taken")
        merged, refs = self.flatten(schema, depth, refs)
        if "const" in merged:
            return merged["const"]
        if "enum" in merged:
            return self.first_of(merged["enum"], merged)
        if "default" in merged and self.checker.takes(merged["default"], merged):
            return merged["default"]
        for keyword in ("anyOf", "oneOf"):
            if keyword in merged:
                return self.branch(merged, keyword, depth, refs)
        for kind in _types(merged):
            try:
                return self.typed(kind, merged, depth, refs)
            except _Unbuildable:
                continue
        raise _Unbuildable("no type of the schema can be built")

    def flatten(
        self, schema: Mapping[str, Any], depth: int, refs: frozenset[str]
    ) -> tuple[dict[str, Any], frozenset[str]]:
        """The schema with its `$ref` and `allOf` merged into its own keywords, and the
        references now being built."""
        self.budget.step()
        if depth > BUILD_DEPTH:
            raise _Unbuildable("the schema nests too deeply")
        merged = {key: value for key, value in schema.items() if key not in ("$ref", "allOf")}
        parts: list[object] = []
        if "$ref" in schema:
            ref = schema["$ref"]
            target = _resolve(self.root, ref)
            if ref in refs:
                raise _Unbuildable("a schema is not built inside itself")
            refs |= {ref}
            parts.append(target)
        if isinstance(schema.get("allOf"), list):
            parts.extend(schema["allOf"])
        for part in parts:
            if part is True:
                continue
            if not isinstance(part, Mapping):
                raise _Unbuildable("no value is taken")
            flat, refs = self.flatten(part, depth + 1, refs)
            merged = _merge(merged, flat)
        return merged, refs

    def first_of(self, values: object, schema: Mapping[str, Any]) -> Any:
        for value in values if isinstance(values, list) else ():
            if self.checker.takes(value, schema):
                return value
        raise _Unbuildable("no value of the enum is taken")

    def branch(
        self, schema: Mapping[str, Any], keyword: str, depth: int, refs: frozenset[str]
    ) -> Any:
        base = {key: value for key, value in schema.items() if key != keyword}
        branches = schema[keyword]
        for branch in branches if isinstance(branches, list) else ():
            if branch is False:
                continue
            try:
                joined = base if branch is True else {**base, "allOf": [branch]}
                value = self.build(joined, depth + 1, refs)
                if self.checker.takes(value, schema):
                    return value
            except _Unbuildable:
                continue
        raise _Unbuildable(f"no branch of {keyword} can be built")

    def typed(
        self, kind: object, schema: Mapping[str, Any], depth: int, refs: frozenset[str]
    ) -> Any:
        if kind == "null":
            return None
        if kind == "boolean":
            return False
        if kind in ("integer", "number"):
            return _number(schema, integer=kind == "integer")
        if kind == "string":
            return self.string(schema)
        if kind == "array":
            return self.array(schema, depth, refs)
        if kind == "object":
            return self.object(schema, depth, refs)
        raise _Unbuildable(f"unknown type {kind!r}")

    def string(self, schema: Mapping[str, Any]) -> str:
        least = _count(schema.get("minLength"))
        if least > CHARACTERS:
            raise _Unbuildable("minLength is over the cap")
        written = schema.get("format")
        value = FORMATS.get(written) if isinstance(written, str) else None
        if value is None:
            value = "a" * least
        self.written += len(value)
        if self.written > SIZE:
            raise _OverBudget("the instance is too large")
        return value

    def array(self, schema: Mapping[str, Any], depth: int, refs: frozenset[str]) -> list[Any]:
        least = _count(schema.get("minItems"))
        if least > ITEMS:
            raise _Unbuildable("minItems is over the cap")
        return [self.build(_item(schema, at), depth + 1, refs) for at in range(least)]

    def object(self, schema: Mapping[str, Any], depth: int, refs: frozenset[str]) -> dict[str, Any]:
        properties = schema.get("properties")
        known: Mapping[str, Any] = properties if isinstance(properties, Mapping) else {}
        required = schema.get("required")
        other = schema.get("additionalProperties", True)
        return {
            name: self.build(known.get(name, other), depth + 1, refs)
            for name in (required if isinstance(required, list) else ())
            if isinstance(name, str)
        }


def _types(schema: Mapping[str, Any]) -> list[object]:
    """The types to try: the ones named, else what the keywords speak of."""
    named = schema.get("type")
    if isinstance(named, str):
        return [named]
    if isinstance(named, list):
        return named
    if any(key in schema for key in ("properties", "required", "additionalProperties")):
        return ["object"]
    if any(key in schema for key in ("items", "prefixItems", "minItems")):
        return ["array"]
    if any(key in schema for key in ("minLength", "maxLength", "format", "pattern")):
        return ["string"]
    if any(key in schema for key in ("minimum", "maximum", "multipleOf")):
        return ["number"]
    return ["null"]


def _item(schema: Mapping[str, Any], at: int) -> object:
    """The schema of an array's item: by its place where the schema lists places."""
    items = schema.get("items", True)
    first = schema.get("prefixItems")
    if isinstance(items, list):
        first, items = items, schema.get("additionalItems", True)
    if isinstance(first, list) and at < len(first):
        return first[at]
    return items


def _count(value: object) -> int:
    """A keyword that counts, such as `minItems`: 0 when it is not one."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return max(0, math.ceil(value))


def _numeric(value: object) -> Fraction | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return Fraction(str(value))


def _bounds(schema: Mapping[str, Any]) -> tuple[Any, Any]:
    """The lower and the upper bound as `(value, exclusive)`, or None where there is none."""
    found: list[tuple[Fraction, bool] | None] = []
    for plain, strict, tighter in (
        ("minimum", "exclusiveMinimum", max),
        ("maximum", "exclusiveMaximum", min),
    ):
        inclusive, exclusive = _numeric(schema.get(plain)), _numeric(schema.get(strict))
        # Draft 4 wrote the exclusive bound as a flag on the plain one.
        flag = schema.get(strict) is True
        bounds = [] if inclusive is None else [(inclusive, flag)]
        if exclusive is not None:
            bounds.append((exclusive, True))
        if len(bounds) == 2 and bounds[0][0] == bounds[1][0]:
            bounds = [bounds[1]]
        found.append(tighter(bounds) if bounds else None)
    return found[0], found[1]


def _in_range(value: int | float, schema: Mapping[str, Any]) -> bool:
    exact = Fraction(str(value))
    low, high = _bounds(schema)
    if low is not None and (exact < low[0] or (low[1] and exact == low[0])):
        return False
    if high is not None and (exact > high[0] or (high[1] and exact == high[0])):
        return False
    step = schema.get("multipleOf")
    if isinstance(step, bool) or not isinstance(step, int | float) or step <= 0:
        return True
    if isinstance(value, int) and isinstance(step, int):
        return value % step == 0
    # As validators divide them: a float quotient that is whole.
    quotient = value / step
    return int(quotient) == quotient


def _number(schema: Mapping[str, Any], *, integer: bool) -> int | float:
    """Zero where the schema takes it, else the number next to the bound that rules zero out."""
    if _in_range(0, schema):
        return 0
    low, high = _bounds(schema)
    up = low is not None and (low[0] > 0 or (low[0] == 0 and low[1]))
    bound = low if up else high
    if bound is None:
        raise _Unbuildable("no number is taken")
    sign = 1 if up else -1
    written = _numeric(schema.get("multipleOf"))
    step: Fraction | None = None
    if written is not None and written > 0:
        step = Fraction(written.numerator) if integer else written
    elif integer:
        step = Fraction(1)
    candidates: list[Fraction] = []
    if step is None:
        other = high if up else low
        candidates.append(bound[0] if not bound[1] else bound[0] + sign)
        if other is not None:
            candidates.append((bound[0] + other[0]) / 2)
    else:
        start = math.ceil(bound[0] / step) if up else math.floor(bound[0] / step)
        candidates.extend((start + sign * at) * step for at in range(8))
    for candidate in candidates:
        value = int(candidate) if candidate.denominator == 1 else float(candidate)
        if _in_range(value, schema):
            return value
    raise _Unbuildable("no number is taken")


def _merge(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    """Two schemas' keywords as one, the tighter of each. It only has to propose well: the
    value is checked against the schema as written."""
    merged = dict(first)
    for key, value in second.items():
        if key not in merged:
            merged[key] = value
            continue
        held = merged[key]
        if key == "properties" and isinstance(held, Mapping) and isinstance(value, Mapping):
            both = dict(held)
            for name, schema in value.items():
                both[name] = {"allOf": [both[name], schema]} if name in both else schema
            merged[key] = both
        elif key == "required" and isinstance(held, list) and isinstance(value, list):
            merged[key] = list(dict.fromkeys(n for n in held + value if isinstance(n, str)))
        elif key == "type":
            merged[key] = _common_types(held, value)
        elif key == "enum" and isinstance(held, list) and isinstance(value, list):
            merged[key] = [
                one for one in held[:ITEMS] if any(_equal(one, other) for other in value[:ITEMS])
            ]
        elif _numeric(held) is not None and _numeric(value) is not None:
            if key in ("minimum", "exclusiveMinimum", "minLength", "minItems"):
                merged[key] = max(held, value)
            elif key in ("maximum", "exclusiveMaximum", "maxLength", "maxItems"):
                merged[key] = min(held, value)
    return merged


def _common_types(first: object, second: object) -> list[object]:
    one = first if isinstance(first, list) else [first]
    two = second if isinstance(second, list) else [second]
    common = [kind for kind in one if kind in two]
    if not common and (
        ("integer" in one and "number" in two) or ("number" in one and "integer" in two)
    ):
        common = ["integer"]
    return common


def _equal(first: object, second: object) -> bool:
    """Whether two JSON values are one value: `true` is not `1`."""
    if isinstance(first, bool) or isinstance(second, bool):
        return first is second
    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(_equal(value, second[key]) for key, value in first.items())
        )
    if isinstance(first, list):
        return (
            isinstance(second, list)
            and len(first) == len(second)
            and all(map(_equal, first, second))
        )
    return first == second


def _is_type(value: object, kind: object) -> bool:
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return not isinstance(value, bool) and (
            isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        )
    if kind == "number":
        return not isinstance(value, bool) and isinstance(value, int | float)
    named = {"string": str, "array": list, "object": dict}
    return isinstance(kind, str) and kind in named and isinstance(value, named[kind])


class _Checker:
    """Whether a value is one the schema takes. It says no to what it cannot judge."""

    def __init__(self, root: object, budget: _Budget) -> None:
        self.root = root
        self.budget = budget

    def takes(self, value: object, schema: object, depth: int = 0) -> bool:
        self.budget.step()
        if schema is True:
            return True
        if depth > CHECK_DEPTH or not isinstance(schema, Mapping):
            return False
        if any(key in schema for key in UNJUDGED):
            return False

        def sub(item: object, other: object) -> bool:
            return self.takes(item, other, depth + 1)

        if "$ref" in schema:
            try:
                target = _resolve(self.root, schema["$ref"])
            except _Unbuildable:
                return False
            if not sub(value, target):
                return False
        if "type" in schema:
            named = schema["type"]
            kinds = named if isinstance(named, list) else [named]
            if not any(_is_type(value, kind) for kind in kinds):
                return False
        if "const" in schema and not _equal(value, schema["const"]):
            return False
        if "enum" in schema and not (
            isinstance(schema["enum"], list) and any(_equal(value, one) for one in schema["enum"])
        ):
            return False
        for keyword in ("allOf", "anyOf", "oneOf"):
            if keyword not in schema:
                continue
            branches = schema[keyword]
            if not isinstance(branches, list):
                return False
            if keyword == "allOf":
                if not all(sub(value, branch) for branch in branches):
                    return False
                continue
            found = 0
            for branch in branches:
                found += sub(value, branch)
                if found and keyword == "anyOf":
                    break
            if found != 1:
                return False
        if isinstance(value, str):
            return "pattern" not in schema and _length(len(value), schema, "Length")
        if isinstance(value, int | float) and not isinstance(value, bool):
            return _in_range(value, schema)
        if isinstance(value, list):
            return self.array(value, schema, depth)
        if isinstance(value, dict):
            return self.object(value, schema, depth)
        return True

    def array(self, value: list[Any], schema: Mapping[str, Any], depth: int) -> bool:
        if "contains" in schema or not _length(len(value), schema, "Items"):
            return False
        if schema.get("uniqueItems") is True:
            for at, item in enumerate(value):
                for other in value[:at]:
                    self.budget.step()
                    if _equal(item, other):
                        return False
        return all(self.takes(item, _item(schema, at), depth + 1) for at, item in enumerate(value))

    def object(self, value: dict[str, Any], schema: Mapping[str, Any], depth: int) -> bool:
        if not _length(len(value), schema, "Properties"):
            return False
        judged = (
            "patternProperties",
            "propertyNames",
            "dependentRequired",
            "dependentSchemas",
            "dependencies",
        )
        if value and any(key in schema for key in judged):
            return False
        required = schema.get("required", [])
        if isinstance(required, list) and any(
            isinstance(name, str) and name not in value for name in required
        ):
            return False
        properties = schema.get("properties")
        known: Mapping[str, Any] = properties if isinstance(properties, Mapping) else {}
        other = schema.get("additionalProperties", True)
        return all(
            self.takes(item, known.get(name, other), depth + 1) for name, item in value.items()
        )


def _length(size: int, schema: Mapping[str, Any], what: str) -> bool:
    """Whether a size is within `min<what>` and `max<what>`."""
    most = schema.get(f"max{what}")
    if isinstance(most, int | float) and not isinstance(most, bool) and size > most:
        return False
    return size >= _count(schema.get(f"min{what}"))
