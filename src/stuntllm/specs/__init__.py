"""Request schemas of the vendor APIs, checked where the mock receives a request.

The mock stands in for a vendor: a request the vendor would refuse, the mock refuses too.
Each module here holds one protocol's request schema — field names, their types and
ranges, the enums, what is required, and (as important) what is not a field at all:
OpenAI answers `Unrecognized request argument supplied`, Anthropic and Gemini answer their
own 400s, and Gemini's proto3 parser rejects any name that is not a field of the message
(`Unknown name "x": Cannot find field`), taking either spelling of the names it does know.
A gateway that passes a parameter through without translating it — or invents one — sends
a body the real vendor would refuse, and these schemas are what catch that before the
compatibility suite pins it as if it were fine.

A schema is a tree of `Node`s; `violations` walks a decoded JSON body against one and
returns every problem as a message in the vendor's own words. The codecs call it before
they describe a request, and refuse with `invalid_request` when the list is not empty.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from typing import Any

JSON_TYPES = (str, int, float, bool, dict, list, type(None))
"""Every type a decoded JSON value can have."""

_NUMERAL = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")
"""A string that holds a JSON number."""


@dataclass(frozen=True)
class Node:
    """One place in a request schema: what may stand there, and what it must look like."""

    kinds: tuple[type, ...] = ()
    """The JSON types allowed: a subset of `JSON_TYPES`."""

    enum: tuple[str, ...] = ()
    """For a string: the values the vendor accepts."""

    minimum: float | None = None
    maximum: float | None = None
    """For a number: the inclusive range the vendor accepts. A boolean is not a number."""

    items: Node | None = None
    """For a list: the schema every element must match."""

    fields: dict[str, Node] = dc_field(default_factory=dict)
    """For an object: the fields the vendor knows, each with its own schema. An object may
    hold only these names — the vendors refuse a body that invents one."""

    required: tuple[str, ...] = ()
    """For an object: the fields a request may not omit."""

    either: tuple[Node, ...] = ()
    """Alternatives: the value must match one of these shapes entirely."""

    aliases: dict[str, str] = dc_field(default_factory=dict)
    """Names a field travels under besides the canonical one, all meaning the same field:
    Gemini's proto3 parser takes `top_k` and `topK` for the same `top_k`."""

    additional: Node | None = None
    """For an object that is a map rather than a record (`logit_bias`, `metadata`): the
    schema every value must match, whatever its key. `None` means the object takes only
    the names in `fields`, and an unknown name is refused."""

    discriminator: str = ""
    """For an object whose shape follows one of its fields (a block's `type`): the field
    that picks the branch."""

    branches: dict[str, Node] = dc_field(default_factory=dict)
    """For a discriminated object: the schema each value of the discriminator field picks."""

    unknown: str = ""
    """How the vendor words a name that is no field of this object, with `{name}` for the
    offending name, `{where}` for the path and `{valid}` for the fields it does know. Empty
    means the neutral wording."""

    missing: str = ""
    """How the vendor words a required field the request omitted, with the same slots."""

    where: str = "$"
    """The path this node stands at, for the message's sake."""

    loc: bool = False
    """The path style: dotted and bare (`messages.0.role`, no `$`), the shape Anthropic's
    pydantic layer reports; the default is the JSON-path-like `$.messages[0].role` that
    Bedrock's wordings quote."""

    quoted: bool = False
    """For a number: a string holding it is taken too, as proto3 JSON takes `"100"`."""

    def at(self, where: str) -> Node:
        """The same schema, standing at another path."""
        return Node(
            kinds=self.kinds,
            enum=self.enum,
            minimum=self.minimum,
            maximum=self.maximum,
            items=self.items,
            fields=self.fields,
            required=self.required,
            either=self.either,
            aliases=self.aliases,
            additional=self.additional,
            discriminator=self.discriminator,
            branches=self.branches,
            unknown=self.unknown,
            missing=self.missing,
            where=where,
            loc=self.loc,
            quoted=self.quoted,
        )

    def _dot(self, part: str) -> str:
        """`where.part`, or a bare `part` at the empty root of a loc-style path."""
        return f"{self.where}.{part}" if self.where else part

    def _index(self, index: int) -> str:
        """The path one element of this list stands at, in this tree's style."""
        return self._dot(str(index)) if self.loc else f"{self.where}[{index}]"

    def _key(self, name: str) -> str:
        """The path one value of this map stands at, in this tree's style."""
        return self._dot(name) if self.loc else f'{self.where}["{name}"]'

    def styled(self, loc: bool) -> Node:
        """This tree, every node reporting its paths in `loc`'s style from here down."""
        return Node(
            kinds=self.kinds,
            enum=self.enum,
            minimum=self.minimum,
            maximum=self.maximum,
            items=self.items.styled(loc) if self.items is not None else None,
            fields={name: node.styled(loc) for name, node in self.fields.items()},
            required=self.required,
            either=tuple(branch.styled(loc) for branch in self.either),
            aliases=self.aliases,
            additional=self.additional.styled(loc) if self.additional is not None else None,
            discriminator=self.discriminator,
            branches={name: branch.styled(loc) for name, branch in self.branches.items()},
            unknown=self.unknown,
            missing=self.missing,
            where=self.where,
            loc=loc,
            quoted=self.quoted,
        )

    def check(self, value: Any) -> list[str]:
        """Every way `value` fails here, as the vendor would say them."""
        if self.either:
            return self._either(value)
        if self.discriminator and isinstance(value, dict):
            return self._discriminated(value)
        if value is None:
            return [] if type(None) in self.kinds else [f"{self.where}: must not be null"]
        value = self._as_number(value)
        wrong_kind = not isinstance(value, self.kinds) or (
            isinstance(value, bool) and bool not in self.kinds
        )
        if wrong_kind:
            return [self._type_message(value)]
        problems: list[str] = []
        if self.enum and isinstance(value, str) and value not in self.enum:
            problems.append(
                f"{self.where}: {value!r} is not one of {', '.join(repr(e) for e in self.enum)}"
            )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if self.minimum is not None and value < self.minimum:
                problems.append(f"{self.where}: {value} is below the minimum of {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                problems.append(f"{self.where}: {value} is above the maximum of {self.maximum}")
        if self.items is not None and isinstance(value, list):
            for index, element in enumerate(value):
                problems.extend(self.items.at(self._index(index)).check(element))
        if (self.fields or self.additional is not None) and isinstance(value, dict):
            problems.extend(self._object_problems(value))
        return problems

    def _as_number(self, value: Any) -> Any:
        """The number a value stands for here: a whole float where an int is declared, which
        SDKs that hold every number as a float send, and, where `quoted`, a numeric string.
        Anything else is returned as it is."""
        if self.quoted and isinstance(value, str) and _NUMERAL.fullmatch(value):
            value = float(value)
        if self.kinds == (int,) and isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    def _type_message(self, value: Any) -> str:
        """What the vendor says when the value's type is not one the field takes."""
        expected = " or ".join(
            "null" if kind is type(None) else kind.__name__ for kind in self.kinds
        )
        got = "null" if value is None else type(value).__name__
        return f"{self.where}: expected {expected}, got {got}"

    def _either(self, value: Any) -> list[str]:
        """The value must match one alternative whole: the best attempt's problems say why not."""
        attempts = [branch.at(self.where).check(value) for branch in self.either]
        return [] if not attempts or min(map(len, attempts)) == 0 else min(attempts, key=len)

    def _discriminated(self, value: dict[str, Any]) -> list[str]:
        """The object's shape follows its discriminator field: the branch it names decides."""
        picked = value.get(self.discriminator)
        branch = self.branches.get(picked) if isinstance(picked, str) else None
        if branch is None:
            known = ", ".join(sorted(self.branches))
            return [
                f"{self.where}: {picked!r} is not a {self.discriminator!r} this API knows ({known})"
            ]
        return branch.at(self.where).check(value)

    def _object_problems(self, value: dict[str, Any]) -> list[str]:
        """A decoded object: every field typed right, nothing invented, nothing required missing."""
        problems: list[str] = []
        seen: set[str] = set()
        valid = ", ".join(self.fields)
        slots = {
            "valid": valid,
            "parent": self.where.rpartition(".")[-1] or self.where,
        }
        for name, item in value.items():
            canonical = self.aliases.get(name, name)
            if canonical in seen:
                problems.append(f"{self.where}: {name!r} repeats the field {canonical!r}")
                continue
            seen.add(canonical)
            known = self.fields.get(canonical)
            if known is None:
                if self.additional is not None:
                    problems.extend(self.additional.at(self._key(name)).check(item))
                else:
                    problems.append(self.unknown.format(name=name, where=self._dot(name), **slots))
            else:
                problems.extend(known.at(self._dot(canonical)).check(item))
        problems.extend(
            self.missing.format(name=name, where=self._dot(name), **slots)
            for name in self.required
            if name not in seen
        )
        return problems


def string(*, enum: tuple[str, ...] = ()) -> Node:
    """A JSON string, optionally one of the values the vendor accepts."""
    return Node(kinds=(str,), enum=enum)


def number(*, minimum: float | None = None, maximum: float | None = None) -> Node:
    """A JSON number — `3`, not `true`: a boolean is not a number to a vendor."""
    return Node(kinds=(int, float), minimum=minimum, maximum=maximum)


def integer(*, minimum: float | None = None, maximum: float | None = None) -> Node:
    """A JSON number that must be whole: `2` and `2.0` yes, `2.5` no, `true` never."""
    return Node(kinds=(int,), minimum=minimum, maximum=maximum)


def quoted(node: Node) -> Node:
    """The number node, taking its value in a string too."""
    return replace(node, quoted=True)


def boolean() -> Node:
    """A JSON boolean."""
    return Node(kinds=(bool,))


def nullable(*nodes: Node) -> Node:
    """Any of the shapes, or an explicit null where the vendor takes one."""
    return Node(either=(*nodes, Node(kinds=(type(None),))))


def array(items: Node) -> Node:
    """A JSON list whose every element matches `items`."""
    return Node(kinds=(list,), items=items)


NEUTRAL_UNKNOWN = '{where}: the name "{name}" is no field of this object'
NEUTRAL_MISSING = '{where}: the field "{name}" is required'
"""The wordings a mapping falls back to when its vendor has none of its own."""


def mapping(
    fields: dict[str, Node],
    *,
    required: tuple[str, ...] = (),
    aliases: dict[str, str] | None = None,
    additional: Node | None = None,
    unknown: str = NEUTRAL_UNKNOWN,
    missing: str = NEUTRAL_MISSING,
) -> Node:
    """A JSON object. A record (`fields` set) refuses a name it does not know, in the
    vendor's words (`unknown`); a map (`additional` set) takes any key, every value
    matching it. `required` names the fields the vendor refuses a request without.
    A tree whose paths must read another way calls `styled` at its root."""
    return Node(
        kinds=(dict,),
        fields=dict(fields),
        required=required,
        aliases=dict(aliases or {}),
        additional=additional,
        unknown=unknown,
        missing=missing,
    )


def anything() -> Node:
    """Any JSON value at all: a field whose contents the vendor does not constrain."""
    return Node(kinds=JSON_TYPES)


def discriminated(by: str, branches: dict[str, Node]) -> Node:
    """A JSON object whose shape follows one of its fields — a block's `type` picking
    between the shapes the API defines for that type."""
    return Node(kinds=(dict,), discriminator=by, branches=dict(branches))
