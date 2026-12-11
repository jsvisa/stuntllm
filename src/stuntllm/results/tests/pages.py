"""Readers of the pages of a site, for the tests that check what the pages say.

A page parses as XML, so it is read as a tree.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

Element = ElementTree.Element
"""An element of a page as it is read."""

ATTRIBUTES = ("href", "src")
"""What a page links to another file by."""


def pages(site: Path) -> list[Element]:
    """Every page of a site, by path."""
    return sorted(site.rglob("*.html"))


def read(page: Path) -> Element:
    """A page as a tree. A page that is not well formed raises here."""
    return ElementTree.fromstring(page.read_text(encoding="utf-8"))


def found(root: Element, tag: str, **attributes: str) -> list[Element]:
    """Every element of a tag whose attributes are, each, what is asked for."""
    return [
        element
        for element in root.iter(tag)
        if all(element.get(name) == value for name, value in attributes.items())
    ]


def said(element: Element) -> str:
    """What an element says, on one line."""
    return " ".join("".join(element.itertext()).split())


def links(page: Path) -> Iterator[tuple[str, str]]:
    """Every link of a page, with the attribute that holds it."""
    for element in read(page).iter():
        for name in ATTRIBUTES:
            address = element.get(name)
            if address is not None:
                yield name, address
