"""The `stuntllm` command: the mock server on a port."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import uvicorn

from stuntllm import __version__
from stuntllm.core.recorder import Recorder
from stuntllm.server import Stuntllm, build_app

DEFAULT_HOST = "127.0.0.1"
"""The server listens on loopback unless told otherwise: its log keeps request bodies."""
DEFAULT_PORT = 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stuntllm",
        description="A mock server for LLM provider APIs: every response is scripted by the test.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"the address to listen on (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"the port to listen on, 0 for a free one (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="keep no request log (for load runs; GET /stuntllm/requests then stays empty)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="print no line per request")
    parser.add_argument(
        "--log-level",
        default="warning",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="the server's own log level (default: warning)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if not args.quiet else logging.WARNING, format="%(message)s"
    )
    app: Stuntllm = build_app(recorder=Recorder(enabled=not args.no_log), access_log=not args.quiet)
    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    config.load()
    listener = config.bind_socket()
    port = listener.getsockname()[1]
    print(
        f"stuntllm {__version__} listening on http://{args.host}:{port}",
        file=sys.stderr,
        flush=True,
    )
    uvicorn.Server(config).run(sockets=[listener])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
