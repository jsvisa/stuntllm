"""The proxy harness: a real LiteLLM proxy process beside the mock.

`litellm.completion()` in the compatibility suite exercises the gateway as a library. A
proxy deployment runs more than that: the config file and its parsing, the callback
registry, the auth layer, the router's deployment choice, and the `/v1` routes themselves.
A hook a gateway adds for one of those layers never runs in a library call — which is why
a library suite can be all green while the proxy misbehaves.

This harness stands the real proxy process up beside the mock the suite already uses, so
those layers can be pinned the same way. The proxy is a subprocess of the test's own
process: a uv venv holds `litellm[proxy]` at the version under test (built once per
version beside the checkout, reused across runs), the config it loads is written from the
test's dict (JSON, which YAML parses as itself), and the deployments' `api_base` points at
the mock running in this process. The version under test is the `litellm` package the
suite already imports, so a matrix run names the same version on both sides of the wire.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

MASTER_KEY = "sk-proxy-test-key"
"""The proxy's key: every request the harness sends carries it, and the auth case proves
the proxy refuses the calls that lack one."""

NO_RETRIES = {"num_retries": 0}
"""The router gives a failed attempt no second one, so a fault maps to exactly one answer."""

DEFAULT_CONFIG: dict[str, Any] = {
    "model_list": [
        {
            "model_name": "gpt-4o",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "{mock}/v1",
                "api_key": "sk-mock",
            },
        },
        {
            "model_name": "claude-sonnet-4-5",
            "litellm_params": {
                "model": "anthropic/claude-sonnet-4-5",
                "api_base": "{mock}",
                "api_key": "sk-mock",
            },
        },
    ],
    "litellm_settings": {"telemetry": False, **NO_RETRIES},
    "general_settings": {"master_key": MASTER_KEY},
}
"""The config most cases run on: one deployment per protocol, both on the mock."""

CALLBACK_MODULE = "proxy_test_callback"
"""The module the hook case writes into the proxy's working folder, and imports by name."""

CALLBACK_SOURCE = '''
"""A callback the proxy harness mounts: it stamps every request before it leaves."""
from litellm.integrations.custom_logger import CustomLogger


class Stamping(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        messages = data.get("messages")
        if isinstance(messages, list):
            data["messages"] = [{"role": "system", "content": "stamped"}] + list(messages)
        return data


handler = Stamping()
'''
"""The hook case's callback, verbatim: a pre-call hook that prepends a system message —
the mechanism a gateway's own guards (cache breakpoints, message reshaping) stand on."""

BLOCKED_CONFIG: dict[str, Any] = {
    **DEFAULT_CONFIG,
    "model_list": [
        *DEFAULT_CONFIG["model_list"],
        {
            "model_name": "blocked-group",
            "litellm_params": {
                "model": "openai/gpt-4o",
                "api_base": "{mock}/v1",
                "api_key": "sk-mock",
            },
            "model_info": {"blocked": True},
        },
    ],
    "litellm_settings": {
        **DEFAULT_CONFIG["litellm_settings"],
        "callbacks": [f"{CALLBACK_MODULE}.handler"],
    },
}
"""A config with the special cases on top of the default one: a group whose only
deployment is `blocked` — upstream refuses it in the router, before any deployment is
picked, which is the behavior a gateway's own callback rewrites — and the custom callback
above, mounted the way a gateway mounts its guards."""

READY_SECONDS = 180.0
"""How long the proxy has to answer its readiness route: the first start of a version
installs its venv, which is minutes; the rest is the proxy's own boot."""


class ProxyProcess:
    """One proxy subprocess, ready when its readiness route answers."""

    def __init__(self, process: subprocess.Popen[bytes], url: str, workdir: Path) -> None:
        self.process = process
        self.url = url
        self.workdir = workdir
        self.config_path = workdir / "proxy.yaml"

    @classmethod
    def start(
        cls,
        bin_path: Path,
        config: dict[str, Any],
        *,
        workdir: Path,
        with_callback: bool = False,
    ) -> ProxyProcess:
        """The proxy on a free port: config and, on `with_callback`, the callback module
        written into `workdir` first, then the process, then the wait for readiness."""
        workdir.mkdir(parents=True, exist_ok=True)
        if with_callback:
            (workdir / f"{CALLBACK_MODULE}.py").write_text(CALLBACK_SOURCE)
        config_path = workdir / "proxy.yaml"
        config_path.write_text(json.dumps(config))
        port = _free_port()
        environment = {
            **os.environ,
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_LOG": "ERROR",
            # the callback module lives in the proxy's own folder
            "PYTHONPATH": f"{workdir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(
                os.pathsep
            ),
        }
        log = (workdir / "proxy.log").open("wb")
        process = subprocess.Popen(
            [
                str(bin_path),
                "--config",
                str(config_path),
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
            ],
            cwd=workdir,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        proxy = cls(process, f"http://127.0.0.1:{port}", workdir)
        proxy._await_ready()
        return proxy

    def _await_ready(self) -> None:
        """The readiness route answers, or the process died trying: its log says why."""
        deadline = time.monotonic() + READY_SECONDS
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"the proxy exited with {self.process.returncode} before it was ready;\n"
                    f"{self.log_tail()}"
                )
            try:
                if httpx.get(f"{self.url}/health/liveliness", timeout=2.0).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"the proxy was not ready in {READY_SECONDS:g} s;\n{self.log_tail()}")

    def log_tail(self) -> str:
        """The proxy's last words, for the error of a start that never came up."""
        log = self.workdir / "proxy.log"
        return log.read_text(errors="replace")[-2000:] if log.exists() else "(no log)"

    def close(self) -> None:
        """The proxy goes, gently first, then not."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)


def filled(config: dict[str, Any], mock_url: str) -> dict[str, Any]:
    """A copy of `config` with `{mock}` filled with the mock's URL, everywhere a string."""

    def fill(value: Any) -> Any:
        if isinstance(value, str):
            return value.format(mock=mock_url)
        if isinstance(value, list):
            return [fill(item) for item in value]
        if isinstance(value, dict):
            return {name: fill(item) for name, item in value.items()}
        return value

    return fill(config)


def venv_litellm(version: str, root: Path) -> Path:
    """The `litellm` executable of `litellm[proxy]==version`, building the venv once.

    The venv sits in `root/.proxy-venv`, one folder per version, reused by the next run of
    the same version; a marker file says the install finished, so a half-built venv is
    built again.
    """
    venv = root / ".proxy-venv" / version
    marker = venv / ".installed"
    if not marker.exists():
        subprocess.run(["uv", "venv", "--python", "3.11", str(venv)], check=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(venv / "bin" / "python"),
                f"litellm[proxy]=={version}",
            ],
            check=True,
        )
        marker.write_text("")
    return venv / "bin" / "litellm"


class ProxyFixture:
    """A ready proxy and the mock behind it, with the log reset between cases."""

    def __init__(self, process: ProxyProcess, mock: Any) -> None:
        self.process = process
        self.url = process.url
        self.mock = mock

    def reset(self) -> None:
        """Forget what earlier cases sent, so a case reads only its own requests."""
        self.mock.reset()

    def close(self) -> None:
        """The proxy goes."""
        self.process.close()

    def post(self, path: str, *, key: str | None = MASTER_KEY, **kwargs: Any) -> httpx.Response:
        """One POST to the proxy, keyed unless `key` says not, with a JSON body."""
        headers = _auth(key, kwargs.pop("headers", None))
        headers["Content-Type"] = "application/json"
        return httpx.post(f"{self.url}{path}", headers=headers, timeout=120, **kwargs)

    def get(self, path: str, *, key: str | None = MASTER_KEY, **kwargs: Any) -> httpx.Response:
        """One GET to the proxy, keyed unless `key` says not."""
        headers = _auth(key, kwargs.pop("headers", None))
        return httpx.get(f"{self.url}{path}", headers=headers, timeout=60, **kwargs)


def _auth(key: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The auth header, or none: the auth case asks for the refusal itself."""
    headers: dict[str, str] = dict(extra or {})
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])
