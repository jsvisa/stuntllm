"""The `stuntllm` command: the mock server on a port.

Each flag has a built-in default, and an optional configuration file (`--config`, or the file
`STUNTLLM_CONFIG` names) can hold what the flags hold. A flag given on the command line beats
the file, and the file beats the built-in default: so a flag that was not given is None here
until the two are combined, by `settings_for`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import uvicorn

from stuntllm import __version__
from stuntllm.config import (
    DEFAULT_HOST,
    DEFAULT_LOG_LEVEL,
    DEFAULT_PORT,
    LEVELS,
    ConfigError,
    Settings,
    config_path,
    load_config,
)
from stuntllm.core.recorder import Recorder
from stuntllm.presets import PRESETS
from stuntllm.server import Stuntllm, build_app
from stuntllm.vendors.models import ProviderError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stuntllm",
        description="A mock server for LLM provider APIs: every response is scripted by the test.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        metavar="FILE",
        help=(
            "a TOML file with the options below, a [defaults] table for every request and "
            "[providers.NAME] tables that stand the mock in for vendors "
            "(STUNTLLM_CONFIG names one too)"
        ),
    )
    parser.add_argument(
        "--preset",
        metavar="NAME",
        choices=list(PRESETS),
        help=(
            "start from a vendor configuration the package ships; the keys of --config's "
            "file beat its (the presets: %(choices)s)"
        ),
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"the address to listen on (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"the port to listen on, 0 for a free one (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        default=None,
        help="keep no request log (for load runs; GET /stuntllm/requests then stays empty)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=None,
        help="print no line per request",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=list(LEVELS),
        help=f"the server's own log level (default: {DEFAULT_LOG_LEVEL})",
    )
    return parser


def settings_for(config: Mapping[str, Any] | None, args: argparse.Namespace) -> Settings:
    """What the command runs with, once the command line and the file are combined.

    `config` is what `load_config` read, or None when no file was named. A flag that was
    given beats the file's key for it; one that was not given is None in `args` and leaves the
    file's key, or the built-in default, in place.
    """
    file = Settings(**config) if config else Settings()
    return Settings(
        host=file.host if args.host is None else args.host,
        port=file.port if args.port is None else args.port,
        log=file.log if args.no_log is None else not args.no_log,
        log_capacity=file.log_capacity,
        quiet=file.quiet if args.quiet is None else args.quiet,
        log_level=file.log_level if args.log_level is None else args.log_level,
        defaults=file.defaults,
        body_limit=file.body_limit,
        log_file=file.log_file,
        vendors=file.vendors,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    path = config_path(args.config)
    try:
        settings = settings_for(load_config(path, preset=args.preset), args)
    except ConfigError as error:
        print(f"stuntllm: {error}", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=logging.INFO if not settings.quiet else logging.WARNING, format="%(message)s"
    )
    try:
        recorder = Recorder(
            enabled=settings.log,
            capacity=settings.log_capacity,
            body_limit=settings.body_limit,
            log_file=settings.log_file,
        )
        app: Stuntllm = build_app(
            recorder=recorder,
            access_log=not settings.quiet,
            defaults=settings.defaults,
            vendors=settings.vendors,
        )
    except OSError as error:
        # The request log's file, which could not be opened.
        print(
            f"stuntllm: {settings.log_file or ''}: log_file: could not be opened: "
            f"{error.strerror or error}",
            file=sys.stderr,
        )
        return 2
    except ProviderError as error:
        # A provider the server cannot answer for: a protocol this build does not serve, or
        # a prefix a route would win over.
        print(f"stuntllm: {error}", file=sys.stderr)
        return 2
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    config.load()
    listener = config.bind_socket()
    port = listener.getsockname()[1]
    print(
        f"stuntllm {__version__} listening on http://{settings.host}:{port}",
        file=sys.stderr,
        flush=True,
    )
    uvicorn.Server(config).run(sockets=[listener])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
