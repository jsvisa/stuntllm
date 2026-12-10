"""The documented shape of the Realtime API's events, checked over a real socket, step by step.

Each event is also checked against the openai SDK's model of it, strictly: the fields the model
names and no others, at every depth.
"""

from pathlib import Path

import pytest

from stuntllm.protocols.openai_realtime.tests.schema import problems_of
from stuntllm.tests import sockets

PACKAGE = Path(__file__).parent.parent
NAMES = sockets.names(PACKAGE, "realtime")


@pytest.mark.parametrize("name", NAMES)
def test_sample(server_url: str, name: str) -> None:
    sockets.run(server_url, PACKAGE, "realtime", name, path="/v1/realtime", check=problems_of)
