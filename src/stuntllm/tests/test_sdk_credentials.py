"""The SDK fixture looks for no credential on this machine.

The tests have no provider credential and must not look for one. A client of Google's SDK that
is given an API key asks for nothing else.

The lookups are replaced here by ones that record being called. They must raise too little to
be trusted with failing: the SDK swallows an error from the certificate lookup, so a raised
error would not reach the test.
"""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.conftest import gemini_sdk

LOOKUPS = (
    "_get_cert_config_path",
    "_get_workload_cert_and_key_paths",
    "_should_use_gke_credential_bundle",
    "get_client_ssl_credentials",
    "check_parameters_for_unauthorized_response",
)
"""What the SDK asks `google-auth` when it looks for a client certificate on the machine."""


def test_building_and_using_the_sdk_clients_reaches_no_credential_lookup(
    server_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import google.auth
    from google.auth.transport import _mtls_helper

    reached: list[str] = []

    def recording(name: str) -> Any:
        def lookup(*args: Any, **options: Any) -> Any:
            reached.append(name)
            return None

        return lookup

    monkeypatch.setattr(google.auth, "default", recording("google.auth.default"))
    for name in LOOKUPS:
        monkeypatch.setattr(_mtls_helper, name, recording(name))
    gemini = gemini_sdk(server_url)
    try:
        assert gemini.models.generate_content(model="m", contents="hi").text == "ok"
        assert gemini.models.embed_content(model="e", contents="hi").embeddings
        assert len(list(gemini.models.generate_content_stream(model="m", contents="hi"))) == 2
    finally:
        gemini.close()
    assert reached == [], "the SDK looked for a credential on this machine"
