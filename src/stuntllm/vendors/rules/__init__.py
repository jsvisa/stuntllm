"""The rule packs a model table may list, by name.

A rule pack is one model family's rules: what a request for one of its models may carry, as
combinations a schema cannot say. Each module here holds one family's packs; `PACKS` names
every pack a table may list, and `refusal` applies a model's packs to a request.
"""

from __future__ import annotations

PACKS: tuple[str, ...] = ()
"""Every rule pack a model table may list."""
