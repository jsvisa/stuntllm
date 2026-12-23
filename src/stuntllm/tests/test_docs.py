"""The README and the pages under `docs/` link to each other and to headings that exist."""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).parents[3]
# The README is also PyPI's page, so it reaches the pages by their address on GitHub.
GITHUB = "https://github.com/jsvisa/stuntllm/blob/main/"
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]

FENCE = re.compile(r"^(>\s*)?```.*?^(>\s*)?```", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"\]\(([^)\s]+)\)|^\[[^\]]+\]:\s*(\S+)", re.MULTILINE)


def prose(page: pathlib.Path) -> str:
    return FENCE.sub("", page.read_text())


def anchors(page: pathlib.Path) -> set[str]:
    """The anchors GitHub gives a page's headings."""
    headings = re.findall(r"^#+\s+(.*)$", prose(page), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_links_resolve(page: pathlib.Path) -> None:
    broken = []
    for match in LINK.finditer(prose(page)):
        link = match[1] or match[2]
        local = link.removeprefix(GITHUB)
        if "://" in local:
            continue
        path, _, anchor = local.partition("#")
        base = ROOT if local != link else page.parent
        target = (base / path).resolve() if path else page
        if not target.exists() or (anchor and anchor not in anchors(target)):
            broken.append(link)
    assert not broken


def test_the_readme_leads_to_every_page() -> None:
    readme = (ROOT / "README.md").read_text()
    pages = [str(page.relative_to(ROOT)) for page in PAGES[1:]]
    assert [page for page in pages if GITHUB + page not in readme] == []
