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
it. Its verdict is one of three: yes, no, or unknown, and only a yes is kept. Unknown is what
it cannot judge (a `pattern` other than Zod's own for a format, in `zod_patterns`; `not`,
`if`, `contains`, `patternProperties`, `propertyNames`, `dependentRequired`, `unevaluated*`,
`$dynamicRef`, a `$ref` that leaves the document or crosses a nested `$id`, a string outside
its `format`, a malformed keyword), and it stays unknown under `anyOf` and `oneOf` until the
other branches settle it.

The request is the caller's to write, so every step of work is charged to one budget, by the
size of what it reads, and there is no instance past it or past a cap on depth or size.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
from collections.abc import Iterator, Mapping
from datetime import date, datetime, time
from fractions import Fraction
from typing import Any, Final, TypeGuard
from urllib.parse import unquote

from stuntllm.core import jsonio
from stuntllm.core.zod_patterns import ZOD_PATTERNS

BUILD_DEPTH: Final = 32
"""How deeply an instance's objects and arrays, and the references on the way, may nest."""
CHECK_DEPTH: Final = 100
"""The same for the walk that checks a value against its schema."""
STEPS: Final = 20_000
"""The most work one instance may take, building, checking and measuring together: a unit for
each schema, value or name read, and more for a long one. It bounds the time one instance can
cost to some tens of milliseconds."""
BATCH_STEPS: Final = 5 * STEPS
"""The most work the instances of one request may take together, as a batch's lines do."""
BATCH_CHARACTERS: Final = 4_000_000
"""The characters of instances one such request is filled with, beyond as many as its schemas
were written with. A schema is filled once and its instance repeated, so a short schema repeated
on many lines would grow the answer: it stays in proportion to what was sent."""
REFERENCE: Final = 1000
"""The longest `$ref` that is followed."""
NUMBER_BITS: Final = 1100
"""The largest integer read, in bits: every float fits."""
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


def instance_of(schema: object, *also: object) -> Any:
    """A minimal instance of `schema`, which takes each schema of `also` too, or `NoInstance`.
    A `$ref` points into `schema`."""
    return _instance(schema, also, _Budget())


class Shared:
    """What the instances of one request cost together: the lines of a batch. A schema is
    filled once however often it is asked for, and every asker gets that one instance, so what
    a batch keeps does not grow with its lines: no one may change it. Past `BATCH_STEPS` of work there are no more
    new ones. Each time a schema is asked for, it adds its own length to the characters there
    are for instances, which start at `BATCH_CHARACTERS`: an instance no longer than its schema
    is always afforded. What is asked for is served in order."""

    def __init__(self) -> None:
        self.steps = BATCH_STEPS
        self.characters = BATCH_CHARACTERS
        self._filled: dict[str, tuple[Any, str] | None] = {}
        """Each schema asked for, with its instance and that as JSON, or None where it has
        none."""

    def instance_of(self, schema: object, *also: object) -> tuple[Any, str]:
        """As `instance_of`, within what is left: the instance and its JSON, both the same
        objects each time the same schema is asked for."""
        try:
            key = jsonio.dumps([schema, *also])
        except (TypeError, ValueError, RecursionError):
            raise NoInstance("the schema cannot be written") from None
        if key not in self._filled:
            self._filled[key] = self._fill(schema, also)
        filled = self._filled[key]
        self.characters += len(key)
        if filled is None or len(filled[1]) > self.characters:
            raise NoInstance("no instance within what one request may cost")
        self.characters -= len(filled[1])
        return filled

    def _fill(self, schema: object, also: tuple[object, ...]) -> tuple[Any, str] | None:
        if self.steps <= 0:
            return None
        budget = _Budget(min(STEPS, self.steps))
        try:
            written = jsonio.dumps(_instance(schema, also, budget))
            # Read back, so that it holds nothing of the request's own objects.
            return json.loads(written), written
        except NoInstance:
            return None
        finally:
            self.steps -= budget.spent


def _instance(schema: object, also: tuple[object, ...], budget: _Budget) -> Any:
    try:
        builder = _Builder(schema, budget)
        goals = [(one, frozenset[str]()) for one in (schema, *also)]
        value = builder.build(goals, 0, frozenset())
        if not all(builder.checker.takes(value, one) is True for one in (schema, *also)):
            raise NoInstance("no value was found that the schema takes")
        # A `const`, `enum` or `default` comes from the request as it is.
        _measure(value, builder.budget)
    except (_Unbuildable, _OverBudget, ArithmeticError, TypeError, ValueError) as error:
        raise NoInstance(str(error)) from None
    except RecursionError:
        raise NoInstance("the schema nests too deeply") from None
    return value


Goal = tuple[object, frozenset[str]]
"""A schema a value has to take, with the references followed to reach it: following one of
them again would build a schema inside itself. Each schema has its own, so two that share a
base do not see each other's."""
Part = tuple[Mapping[str, Any], frozenset[str]]
"""A goal whose keywords apply, once its `$ref` and `allOf` are goals of their own."""
Used = frozenset[tuple[int, str]]
"""The `anyOf`s and `oneOf`s a branch has been taken from, by schema and keyword."""


class _Budget:
    def __init__(self, steps: int = STEPS) -> None:
        self.steps = self.left = steps

    @property
    def spent(self) -> int:
        return self.steps - max(self.left, 0)

    def charge(self, cost: int = 1) -> None:
        self.left -= cost
        if self.left < 0:
            raise _OverBudget("the schema takes too much work")


def _weight(value: object) -> int:
    """What reading one value costs: more for a long string or a long integer."""
    if isinstance(value, str):
        return 1 + len(value) // 64
    if isinstance(value, int):
        return 1 + value.bit_length() // 64
    return 1


def _measure(value: object, budget: _Budget) -> None:
    """Refuse a value too large or too deep to send, or one that has no JSON."""
    found = [(value, 0)]
    size = 0
    while found:
        item, depth = found.pop()
        budget.charge(_weight(item))
        size += 1
        if isinstance(item, str):
            size += len(item)
            # A lone surrogate is no text, and no answer may send one.
            item.encode()
        elif isinstance(item, int):
            size += item.bit_length() // 3
        elif isinstance(item, dict):
            budget.charge(len(item))
            size += sum(len(key) for key in item)
            for key in item:
                key.encode()
            found.extend((one, depth + 1) for one in item.values())
        elif isinstance(item, list):
            budget.charge(len(item))
            found.extend((one, depth + 1) for one in item)
        elif isinstance(item, float) and not math.isfinite(item):
            raise _OverBudget("a number that JSON cannot write")
        if size > SIZE or depth > BUILD_DEPTH:
            raise _OverBudget("the instance is too large")
    # An endless integer has no wire form.
    jsonio.dumps(value)


def _nested_base(schema: object, root: object) -> bool:
    """Whether a schema below the root has an `$id`, which changes what a `$ref` in it
    points into."""
    return schema is not root and isinstance(schema, Mapping) and isinstance(schema.get("$id"), str)


def _resolve(root: object, ref: object, budget: _Budget) -> object:
    """What a local `$ref` points at: a JSON pointer, percent-encoded as a URI fragment."""
    if not isinstance(ref, str):
        raise _Unbuildable("a $ref is a string")
    budget.charge(1 + len(ref) // 8)
    if len(ref) > REFERENCE or not (ref == "#" or ref.startswith("#/")):
        raise _Unbuildable("only a short local $ref is followed")
    target = root
    for part in unquote(ref[2:]).split("/") if ref != "#" else ():
        name = part.replace("~1", "/").replace("~0", "~")
        if isinstance(target, Mapping) and name in target:
            target = target[name]
        elif (
            isinstance(target, list)
            and name.isascii()
            and name.isdecimal()
            and int(name) < len(target)
        ):
            target = target[int(name)]
        else:
            raise _Unbuildable(f"$ref {ref!r} points at nothing")
        if _nested_base(target, root):
            raise _Unbuildable("a $ref across a nested $id is not followed")
    return target


class _Builder:
    """Proposes a value for some schemas; `checker` says whether it stands."""

    def __init__(self, root: object, budget: _Budget) -> None:
        self.root = root
        self.budget = budget
        self.checker = _Checker(root, self.budget)
        self.written = 0

    def build(self, goals: list[Goal], depth: int, used: Used) -> Any:
        self.budget.charge()
        if depth > BUILD_DEPTH:
            raise _Unbuildable("the schema nests too deeply")
        parts = self.flatten(goals)
        if not parts:
            return None
        for schema, _ in parts:
            if "const" in schema:
                return schema["const"]
        for schema, _ in parts:
            if "enum" in schema:
                return self.first_of(schema["enum"], parts)
        for schema, _ in parts:
            if "default" in schema and self.holds(schema["default"], parts):
                return schema["default"]
        for keyword in ("anyOf", "oneOf"):
            for schema, refs in parts:
                if keyword in schema and (id(schema), keyword) not in used:
                    return self.branch(goals, (schema, refs), keyword, depth, used)
        for kind in self.types(parts):
            self.budget.charge()
            try:
                return self.typed(kind, parts, depth)
            except _Unbuildable:
                continue
        raise _Unbuildable("no type of the schema can be built")

    def flatten(self, goals: list[Goal]) -> list[Part]:
        """Every schema whose keywords apply: the goals, what they refer to and the members of
        their `allOf`, each once."""
        stack = goals[::-1]
        seen: set[tuple[int, frozenset[str]]] = set()
        parts: list[Part] = []
        while stack:
            schema, refs = stack.pop()
            self.budget.charge()
            if schema is True:
                continue
            if not isinstance(schema, Mapping) or _nested_base(schema, self.root):
                raise _Unbuildable("no value is taken")
            if (id(schema), refs) in seen:
                continue
            seen.add((id(schema), refs))
            parts.append((schema, refs))
            more: list[Goal] = []
            if "$ref" in schema:
                ref = schema["$ref"]
                target = _resolve(self.root, ref, self.budget)
                if ref in refs or len(refs) >= BUILD_DEPTH:
                    raise _Unbuildable("a schema is not built inside itself")
                more.append((target, refs | {ref}))
            if "allOf" in schema:
                members = schema["allOf"]
                if not isinstance(members, list):
                    raise _Unbuildable("allOf is a list")
                self.budget.charge(len(members))
                more.extend((member, refs) for member in members)
            stack.extend(reversed(more))
        return parts

    def holds(self, value: object, parts: list[Part]) -> bool:
        return all(self.checker.takes(value, schema) is True for schema, _ in parts)

    def first_of(self, values: object, parts: list[Part]) -> Any:
        for value in values if isinstance(values, list) else ():
            self.budget.charge()
            if self.holds(value, parts):
                return value
        raise _Unbuildable("no value of the enum is taken")

    def branch(self, goals: list[Goal], part: Part, keyword: str, depth: int, used: Used) -> Any:
        schema, refs = part
        branches = schema[keyword]
        for branch in branches if isinstance(branches, list) else ():
            self.budget.charge()
            if branch is False:
                continue
            taken = used | {(id(schema), keyword)}
            held: list[Goal] = [*goals, (branch, refs)]
            try:
                # With its tags, then with what it requires alone.
                tags = self.tags(schema, branch, refs)
            except _Unbuildable:
                continue
            tagged: list[list[Goal]] = [[*held, ({"required": tags}, refs)]] if tags else []
            for attempt in (*tagged, held):
                try:
                    value = self.build(attempt, depth + 1, taken)
                    if self.checker.takes(value, schema) is True:
                        return value
                except _Unbuildable:
                    continue
        raise _Unbuildable(f"no branch of {keyword} can be built")

    def tags(self, union: Mapping[str, Any], branch: object, refs: frozenset[str]) -> list[str]:
        """The properties of a union's branch that say which branch a value is: each one with a
        single value, and the `discriminator`'s. Pydantic leaves a tag with a default out of
        `required`, and two branches then take `{}` alike, so `oneOf` takes it from neither;
        a validator that reads the tag first takes no value without it."""
        named = union.get("discriminator")
        discriminator = named.get("propertyName") if isinstance(named, Mapping) else None
        found: dict[str, None] = {}
        for schema, _ in self.flatten([(branch, refs)]):
            properties = schema.get("properties")
            if not isinstance(properties, Mapping):
                continue
            self.budget.charge(len(properties))
            for name, one in properties.items():
                if name == discriminator or (isinstance(one, Mapping) and _is_constant(one)):
                    found[name] = None
        return list(found)

    def types(self, parts: list[Part]) -> list[str]:
        """The types to try: the ones every declaration names, else what the keywords speak
        of."""
        common: list[str] | None = None
        for schema, _ in parts:
            if "type" in schema:
                named = schema["type"]
                listed = named if isinstance(named, list) else [named]
                self.budget.charge(len(listed))
                kinds = [kind for kind in listed if isinstance(kind, str)]
                common = kinds if common is None else _common_types(common, kinds)
        if common is not None:
            return common
        for kind, keywords in INFERRED_TYPES:
            if any(key in schema for schema, _ in parts for key in keywords):
                return [kind]
        return ["null"]

    def typed(self, kind: str, parts: list[Part], depth: int) -> Any:
        if kind == "null":
            return None
        if kind == "boolean":
            return False
        if kind in ("integer", "number"):
            return self.number(parts, integer=kind == "integer")
        if kind == "string":
            return self.string(parts)
        if kind == "array":
            return self.array(parts, depth)
        if kind == "object":
            return self.object(parts, depth)
        raise _Unbuildable(f"unknown type {kind!r}")

    def number(self, parts: list[Part], *, integer: bool) -> int | float:
        """Zero where the schemas take it, else the number next to the bound that rules zero
        out."""
        schemas = [schema for schema, _ in parts]
        self.budget.charge(len(schemas))

        def taken(value: int | float) -> bool:
            self.budget.charge(len(schemas))
            return all(_in_range(value, schema) for schema in schemas)

        if taken(0):
            return 0
        lows, highs = zip(*(_bounds(schema) for schema in schemas), strict=True)
        low = max((one for one in lows if one is not None), default=None)
        high = min(
            (one for one in highs if one is not None),
            key=lambda bound: (bound[0], not bound[1]),
            default=None,
        )
        up = low is not None and (low[0] > 0 or (low[0] == 0 and low[1]))
        bound = low if up else high
        if bound is None:
            raise _Unbuildable("no number is taken")
        sign = 1 if up else -1
        step = Fraction(1) if integer else None
        for schema in schemas:
            written = schema.get("multipleOf")
            if _is_number(written) and written > 0:
                # A decimal as it was written: 0.1 and not the float nearest it.
                exact = _exact(written)
                if isinstance(written, float):
                    exact = Fraction(str(written))
                if step is None:
                    step = exact
                else:
                    step = Fraction(
                        math.lcm(step.numerator, exact.numerator),
                        math.gcd(step.denominator, exact.denominator),
                    )
                self.budget.charge(1 + step.numerator.bit_length() // 64)
        if step is not None and integer:
            step = Fraction(step.numerator)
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
            if taken(value):
                return value
        raise _Unbuildable("no number is taken")

    def string(self, parts: list[Part]) -> str:
        least = max(_count(schema.get("minLength")) for schema, _ in parts)
        if least > CHARACTERS:
            raise _Unbuildable("minLength is over the cap")
        value = None
        for schema, _ in parts:
            if value is None:
                value = _zod(schema)
        for schema, _ in parts:
            written = schema.get("format")
            if value is None and isinstance(written, str):
                value = FORMATS.get(written)
        if value is None:
            value = "a" * least
        self.written += len(value)
        if self.written > SIZE:
            raise _OverBudget("the instance is too large")
        self.budget.charge(_weight(value))
        return value

    def array(self, parts: list[Part], depth: int) -> list[Any]:
        least = max(_count(schema.get("minItems")) for schema, _ in parts)
        if least > ITEMS:
            raise _Unbuildable("minItems is over the cap")
        built = []
        for at in range(least):
            self.budget.charge(len(parts))
            goals = [(_item(schema, at), refs) for schema, refs in parts]
            built.append(self.build(goals, depth + 1, frozenset()))
        return built

    def object(self, parts: list[Part], depth: int) -> dict[str, Any]:
        required: dict[str, None] = {}
        for schema, _ in parts:
            names = schema.get("required")
            if isinstance(names, list):
                self.budget.charge(len(names))
                required.update(dict.fromkeys(name for name in names if isinstance(name, str)))
        built = {}
        for name in required:
            self.budget.charge(len(parts) + _weight(name))
            goals: list[Goal] = []
            for schema, refs in parts:
                properties = schema.get("properties")
                if isinstance(properties, Mapping) and name in properties:
                    goals.append((properties[name], refs))
                elif "additionalProperties" in schema:
                    goals.append((schema["additionalProperties"], refs))
            built[name] = self.build(goals, depth + 1, frozenset())
        return built


INFERRED_TYPES: Final = (
    ("object", ("properties", "required", "additionalProperties")),
    ("array", ("items", "prefixItems", "minItems")),
    ("string", ("minLength", "maxLength", "format", "pattern")),
    ("number", ("minimum", "maximum", "multipleOf")),
)
"""The type a schema that names none is built as, by the first of these keywords it has."""


def _item(schema: Mapping[str, Any], at: int) -> object:
    """The schema of an array's item: by its place where the schema lists places."""
    items = schema.get("items", True)
    first = schema.get("prefixItems")
    if isinstance(items, list):
        first, items = items, schema.get("additionalItems", True)
    if isinstance(first, list) and at < len(first):
        return first[at]
    return items


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _count(value: object) -> int:
    """A keyword that counts, such as `minItems`: 0 when it is not one."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return max(0, math.ceil(value))


def _exact(value: int | float) -> Fraction:
    """A number's exact value: a float's is the binary one, which validators compare by."""
    if isinstance(value, int) and value.bit_length() > NUMBER_BITS:
        raise _Unbuildable("a number is too large")
    return Fraction(value)


Bound = tuple[Fraction, bool]
"""A bound and whether it is exclusive."""


def _bounds(schema: Mapping[str, Any]) -> tuple[Bound | None, Bound | None]:
    """The lower and the upper bound of one schema, or None where there is none."""
    found: list[Bound | None] = []
    for plain, strict, upper in (
        ("minimum", "exclusiveMinimum", False),
        ("maximum", "exclusiveMaximum", True),
    ):
        bounds: list[Bound] = []
        inclusive, exclusive = schema.get(plain), schema.get(strict)
        if _is_number(inclusive):
            # Draft 4 wrote the exclusive bound as a flag on the plain one.
            bounds.append((_exact(schema[plain]), exclusive is True))
        if _is_number(exclusive):
            bounds.append((_exact(schema[strict]), True))
        if not bounds:
            found.append(None)
        elif upper:
            found.append(min(bounds, key=lambda bound: (bound[0], not bound[1])))
        else:
            found.append(max(bounds))
    return found[0], found[1]


def _in_range(value: int | float, schema: Mapping[str, Any]) -> bool:
    exact = _exact(value)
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


def _common_types(first: list[str], second: list[str]) -> list[str]:
    held = set(second)
    common = [kind for kind in first if kind in held]
    if not common and (
        ("integer" in first and "number" in held) or ("number" in first and "integer" in held)
    ):
        common = ["integer"]
    return common


def _equal(first: object, second: object, budget: _Budget, depth: int = 0) -> bool:
    """Whether two JSON values are one value: `true` is not `1`."""
    budget.charge(_weight(first))
    if depth > CHECK_DEPTH:
        raise _OverBudget("a value nests too deeply")
    if isinstance(first, bool) or isinstance(second, bool):
        return first is second
    if isinstance(first, dict):
        if not isinstance(second, dict) or len(first) != len(second):
            return False
        budget.charge(len(first))
        return all(
            key in second and _equal(value, second[key], budget, depth + 1)
            for key, value in first.items()
        )
    if isinstance(first, list):
        return (
            isinstance(second, list)
            and len(first) == len(second)
            and all(
                _equal(one, other, budget, depth + 1)
                for one, other in zip(first, second, strict=True)
            )
        )
    return first == second


def _is_constant(schema: Mapping[str, Any]) -> bool:
    listed = schema.get("enum")
    return "const" in schema or (isinstance(listed, list) and len(listed) == 1)


KINDS: Final = ("null", "boolean", "integer", "number", "string", "array", "object")


def _is_type(value: object, kind: str) -> bool:
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return not isinstance(value, bool) and (
            isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        )
    if kind == "number":
        return _is_number(value)
    return isinstance(value, {"string": str, "array": list, "object": dict}[kind])


def _matches(pattern: str) -> Any:
    return re.compile(pattern, re.ASCII).fullmatch


_ZONE = r"([Zz]|[+-]\d\d:\d\d)"
_CLOCK = r"\d\d:\d\d:\d\d(\.\d+)?" + _ZONE
_DAY = r"\d{4}-\d\d-\d\d"
_LABEL = r"[A-Za-z0-9-]{1,63}"

_SHAPES: Final = {
    "date-time": (_matches(_DAY + "[Tt]" + _CLOCK), datetime.fromisoformat),
    "date": (_matches(_DAY), date.fromisoformat),
    "time": (_matches(_CLOCK), time.fromisoformat),
    "duration": (
        _matches(r"P(?!$)(\d+Y)?(\d+M)?(\d+W)?(\d+D)?(T(?=\d)(\d+H)?(\d+M)?(\d+S)?)?"),
        None,
    ),
    "email": (_matches(r"[^@\s]+@[^@\s]+"), None),
    "idn-email": (_matches(r"[^@\s]+@[^@\s]+"), None),
    "hostname": (_matches(rf"{_LABEL}(\.{_LABEL})*"), None),
    "idn-hostname": (_matches(r"[^\s/@:]+"), None),
    "uri": (_matches(r"[A-Za-z][A-Za-z0-9+.-]*:\S*"), None),
    "url": (_matches(r"[A-Za-z][A-Za-z0-9+.-]*:\S*"), None),
    "iri": (_matches(r"[A-Za-z][A-Za-z0-9+.-]*:\S*"), None),
    "uri-reference": (_matches(r"\S*"), None),
    "iri-reference": (_matches(r"\S*"), None),
    "uuid": (_matches(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"), None),
    "ipv4": (_matches(r"[0-9.]+"), ipaddress.IPv4Address),
    "ipv6": (_matches(r"[0-9a-fA-F:.]+"), ipaddress.IPv6Address),
}
"""How a string of each `format` in `FORMATS` is read: its form, then whether it parses."""


def _fits(value: str, written: str) -> bool:
    """Whether a string is surely of a format."""
    form, parse = _SHAPES[written]
    if len(value) > 2048 or not form(value):
        return False
    if parse is not None:
        try:
            parse(value)
        except ValueError:
            return False
    return True


def _zod(schema: Mapping[str, Any]) -> str | None:
    """The string that fills a schema whose `pattern` is one of Zod's."""
    pattern = schema.get("pattern")
    return ZOD_PATTERNS.get(pattern) if isinstance(pattern, str) else None


Verdict = bool | None
"""Whether a schema takes a value; None where that cannot be said."""


class _Checker:
    """Whether a value is one the schema takes."""

    def __init__(self, root: object, budget: _Budget) -> None:
        self.root = root
        self.budget = budget

    def takes(self, value: object, schema: object, depth: int = 0) -> Verdict:
        self.budget.charge()
        if isinstance(schema, bool):
            return schema
        if depth > CHECK_DEPTH or not isinstance(schema, Mapping):
            return None
        verdict: Verdict = True
        # Every keyword has to take the value: one no settles it, whatever is unknown.
        for found in self.keywords(value, schema, depth):
            if found is False:
                return False
            if found is None:
                verdict = None
        return verdict

    def keywords(self, value: object, schema: Mapping[str, Any], depth: int) -> Iterator[Verdict]:
        if _nested_base(schema, self.root):
            # Its references point elsewhere, so nothing under it can be read.
            yield None
            return
        if any(key in schema for key in UNJUDGED):
            yield None
        if "$ref" in schema:
            try:
                target = _resolve(self.root, schema["$ref"], self.budget)
            except _Unbuildable:
                yield None
            else:
                yield self.takes(value, target, depth + 1)
        if "type" in schema:
            yield self.of_type(value, schema["type"])
        if "const" in schema:
            yield _equal(value, schema["const"], self.budget)
        if "enum" in schema:
            listed = schema["enum"]
            yield (
                any(_equal(value, one, self.budget) for one in listed)
                if isinstance(listed, list)
                else None
            )
        yield from self.combined(value, schema, depth)
        if isinstance(value, str):
            yield from self.string(value, schema)
        elif isinstance(value, int | float) and not isinstance(value, bool):
            yield self.number(value, schema)
        elif isinstance(value, list):
            yield from self.array(value, schema, depth)
        elif isinstance(value, dict):
            yield from self.object(value, schema, depth)

    def of_type(self, value: object, named: object) -> Verdict:
        listed = named if isinstance(named, list) else [named]
        self.budget.charge(len(listed))
        known = [kind for kind in listed if isinstance(kind, str) and kind in KINDS]
        if any(_is_type(value, kind) for kind in known):
            return True
        return False if len(known) == len(listed) else None

    def combined(self, value: object, schema: Mapping[str, Any], depth: int) -> Iterator[Verdict]:
        for keyword in ("allOf", "anyOf", "oneOf"):
            if keyword not in schema:
                continue
            branches = schema[keyword]
            if not isinstance(branches, list):
                yield None
            elif keyword == "allOf":
                for branch in branches:
                    yield self.takes(value, branch, depth + 1)
            else:
                taken = unknown = 0
                for branch in branches:
                    found = self.takes(value, branch, depth + 1)
                    taken += found is True
                    unknown += found is None
                    if taken > (keyword == "oneOf"):
                        break
                if keyword == "anyOf":
                    yield True if taken else None if unknown else False
                else:
                    # An unknown branch may be a second one that takes the value.
                    yield False if taken > 1 else None if unknown else taken == 1

    def string(self, value: str, schema: Mapping[str, Any]) -> Iterator[Verdict]:
        if "pattern" in schema:
            # No expression a request sends is run. Zod's own are known to take one string.
            self.budget.charge(_weight(schema["pattern"]))
            yield True if _zod(schema) == value else None
        yield _length(len(value), schema, "Length")
        written = schema.get("format")
        if isinstance(written, str) and written in _SHAPES:
            self.budget.charge(_weight(value))
            # A format is an assertion to some validators and a note to others.
            yield True if _fits(value, written) else None

    def number(self, value: int | float, schema: Mapping[str, Any]) -> Verdict:
        self.budget.charge(_weight(value))
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
            flag = key.startswith("exclusive") and isinstance(schema.get(key), bool)
            if key in schema and not (flag or _is_number(schema[key])):
                return None
        return _in_range(value, schema)

    def array(self, value: list[Any], schema: Mapping[str, Any], depth: int) -> Iterator[Verdict]:
        if "contains" in schema or not isinstance(schema.get("prefixItems", []), list):
            yield None
        yield _length(len(value), schema, "Items")
        if schema.get("uniqueItems") is True:
            yield not any(
                _equal(item, other, self.budget)
                for at, item in enumerate(value)
                for other in value[:at]
            )
        for at, item in enumerate(value):
            yield self.takes(item, _item(schema, at), depth + 1)

    def object(
        self, value: dict[str, Any], schema: Mapping[str, Any], depth: int
    ) -> Iterator[Verdict]:
        yield _length(len(value), schema, "Properties")
        judged = (
            "patternProperties",
            "propertyNames",
            "dependentRequired",
            "dependentSchemas",
            "dependencies",
        )
        if value and any(key in schema for key in judged):
            yield None
        required = schema.get("required", [])
        if isinstance(required, list):
            self.budget.charge(len(required))
            yield all(name in value for name in required if isinstance(name, str))
        else:
            yield None
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            yield None
            return
        # A name a pattern matches is not an additional one, and patterns are not evaluated.
        other = True if "patternProperties" in schema else schema.get("additionalProperties", True)
        for name, item in value.items():
            self.budget.charge(_weight(name))
            yield self.takes(item, properties.get(name, other), depth + 1)


def _length(size: int, schema: Mapping[str, Any], what: str) -> Verdict:
    """Whether a size is within `min<what>` and `max<what>`."""
    least, most = schema.get(f"min{what}", 0), schema.get(f"max{what}", size)
    if not (_is_number(least) and _is_number(most)):
        return None
    return bool(least <= size <= most)
