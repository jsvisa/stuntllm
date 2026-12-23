"""As much of the protocol buffer language as `spec_drift.py` reads Google's APIs with.

Messages, enums, fields, `oneof`, `map` and nesting; services and options are passed over,
except `OUTPUT_ONLY`, which marks a field a request does not carry. An imported type whose
file was not read is opaque: anything may stand there.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

TOKEN = re.compile(
    r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[\w.]+|\S""", re.DOTALL
)


@dataclass(frozen=True)
class Field:
    name: str
    """The name in JSON."""
    proto_name: str
    type: str
    scope: str
    """The message the type's name is looked up from."""
    repeated: bool = False
    mapped: bool = False
    output_only: bool = False


@dataclass
class Schema:
    messages: dict[str, list[Field]] = field(default_factory=dict)
    enums: dict[str, list[str]] = field(default_factory=dict)

    def resolve(self, name: str, scope: str) -> str | None:
        """The full name of the message or enum `name` means inside `scope`."""
        parts = scope.split(".")
        for depth in range(len(parts), -1, -1):
            found = ".".join([*parts[:depth], name])
            if found in self.messages or found in self.enums:
                return found
        return name if name in self.messages or name in self.enums else None


def json_name(name: str) -> str:
    first, *rest = name.split("_")
    return first + "".join(part[:1].upper() + part[1:] for part in rest)


def parse(sources: Iterable[str]) -> Schema:
    schema = Schema()
    for source in sources:
        tokens = [t for t in TOKEN.findall(source) if not t.startswith(("//", "/*"))]
        _File(tokens, schema).read()
    return schema


class _File:
    def __init__(self, tokens: list[str], schema: Schema) -> None:
        self.tokens = tokens
        self.at = 0
        self.schema = schema
        self.package = ""

    def take(self) -> str:
        self.at += 1
        return self.tokens[self.at - 1]

    def skip_statement(self) -> str:
        """To the end of a statement or of a block; what was passed over."""
        start, depth = self.at, 0
        while self.at < len(self.tokens):
            token = self.take()
            if token in "{[(":
                depth += 1
            elif token in "}])":
                depth -= 1
                if depth == 0 and token == "}":
                    break
            elif token == ";" and depth == 0:
                break
        return " ".join(self.tokens[start : self.at])

    def read(self) -> None:
        while self.at < len(self.tokens):
            token = self.tokens[self.at]
            if token == "package":
                self.take()
                self.package = self.take()
            elif token in ("message", "enum"):
                self.take()
                self.block(token, self.package, self.take())
            else:
                self.skip_statement()

    def block(self, kind: str, scope: str, name: str) -> None:
        full = f"{scope}.{name}" if scope else name
        assert self.take() == "{"
        if kind == "enum":
            values = self.schema.enums[full] = []
            while (token := self.tokens[self.at]) != "}":
                if token not in ("option", "reserved", ";"):
                    values.append(token)
                self.skip_statement()
            self.take()
            return
        fields = self.schema.messages[full] = []
        inside = 0  # how many `oneof` blocks are open
        while True:
            token = self.tokens[self.at]
            if token == "}":
                self.take()
                if not inside:
                    return
                inside -= 1
            elif token in ("message", "enum"):
                self.take()
                self.block(token, full, self.take())
            elif token == "oneof":
                self.at += 3  # oneof NAME {
                inside += 1
            elif token in ("option", "reserved", "extensions", ";"):
                self.skip_statement()
            else:
                fields.append(self.field(full))

    def field(self, scope: str) -> Field:
        repeated = mapped = False
        kind = self.take()
        if kind in ("repeated", "optional", "required"):
            repeated = kind == "repeated"
            kind = self.take()
        if kind == "map":
            mapped = True
            assert self.take() == "<"
            self.take()  # the key's type
            assert self.take() == ","
            kind = self.take()
            assert self.take() == ">"
        name = self.take()
        rest = self.skip_statement()
        told = re.search(r'json_name = "(\w+)"', rest)
        return Field(
            name=told[1] if told else json_name(name),
            proto_name=name,
            type=kind,
            scope=scope,
            repeated=repeated,
            mapped=mapped,
            output_only="OUTPUT_ONLY" in rest,
        )
