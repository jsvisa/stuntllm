"""steps: a request of a sample names what the answers before it said."""

import json
from pathlib import Path

import httpx
import pytest

from stuntllm.tests import steps

FLOW = {
    "source": {"kind": "documentation", "pinned": False},
    "samples": [
        {
            "name": "then_a_download",
            "steps": [
                {
                    "request": {"method": "GET", "path": "/start"},
                    "response": {
                        "status": 200,
                        "body": {
                            "name": "models/m/operations/1",
                            "response": {"videos": [{"uri": "/files/1"}]},
                        },
                    },
                },
                {
                    "request": {"method": "GET", "path": "{response.videos.0.uri}?of={name}"},
                    "response": {"status": 200},
                },
            ],
        }
    ],
}


def test_a_step_names_a_field_inside_an_earlier_answer(tmp_path: Path) -> None:
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "flow.json").write_text(json.dumps(FLOW))
    seen: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/start":
            return httpx.Response(200, json=FLOW["samples"][0]["steps"][0]["response"]["body"])
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(answer), base_url="http://mock") as http:
        steps.run(http, tmp_path, "flow", "then_a_download")
    assert seen == ["/start", "/files/1"]


def test_a_name_no_earlier_answer_gave_is_an_error() -> None:
    """A string that names no field is sent as it is; a field no earlier answer gave has no
    value to put in its place, which is a fault of the sample."""
    assert steps._fill("/v1beta/models", {"name": "op-1"}) == "/v1beta/models"
    assert steps._fill("{name}/operations/1", {"name": "op-1"}) == "op-1/operations/1"
    with pytest.raises(KeyError):
        steps._fill("{response.videos}", {"name": "op-1"})
