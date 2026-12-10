"""Settings shared by the models in `core`."""

from pydantic import ConfigDict

STRICT = ConfigDict(frozen=True, extra="forbid")
