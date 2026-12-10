"""The pytest plugin: the mock as a fixture.

pytest loads this module through the package's entry point, so it is imported at the start of
every pytest run in which the package is installed. That is why two things hold for it. It
imports pytest and nothing else of this package: it is the one module of the package that needs
pytest. And it imports the mock only when the fixture is used, so that a pytest run which
never asks for a mock does not pay for the server.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from stuntllm.testing import Running


@pytest.fixture
def stuntllm() -> Iterator[Running]:
    """The mock for this test alone: every registered protocol, on a free port of the loopback.

    It is stopped when the test ends, whether the test passed or not. `url` is the client's
    base URL, `requests()` the request log and `reset()` forgets everything received so far.
    A test that wants fewer protocols, no log or a default directive calls `running()`.
    """
    from stuntllm.testing import running

    with running() as mock:
        yield mock
