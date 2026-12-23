"""Keep a client under test from reaching anything but the mock.

A client on a developer's machine may hold that developer's real login, and one variable it
does not read is enough for a request to leave the machine. So a client is run only where the
kernel stops it:

- on macOS, under `sandbox-exec`: one loopback port is reachable, and the real configuration
  directories, the keychain and other credential files cannot be read or written;
- on Linux, in a network namespace that has a loopback interface and nothing else, which the
  caller makes, with the same directories and files covered where they exist
  (`tools/confine.sh`).

`verify` tries to get out before any client runs, and refuses to go on when it can.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HIDDEN = (
    ".claude",
    ".claude.json",
    ".codex",
    ".config",
    ".aws",
    ".ssh",
    ".netrc",
    ".npmrc",
    "Library/Keychains",
)
"""Under the real home directory: what a confined client can neither read nor write."""

PROFILE = """(version 1)
(allow default)
(deny network-outbound)
(allow network-outbound (remote ip "localhost:{port}"))
(deny file-read* file-write* {hidden} (subpath "/Library/Application Support/ClaudeCode"))
(deny mach-lookup
  (global-name "com.apple.SecurityServer") (global-name "com.apple.securityd.xpc"))
"""

ESCAPE = """
import errno, socket, sys
connection = socket.socket()
connection.settimeout(5)
try:
    connection.connect(("1.1.1.1", 443))
except OSError as error:
    stopped = (errno.EPERM, errno.EACCES, errno.ENETUNREACH, errno.EHOSTUNREACH)
    sys.exit(0 if error.errno in stopped else 1)
sys.exit(1)
"""
"""Exits with 0 only when the kernel itself refuses the way out: a time-out proves nothing."""


class UnconfinedError(RuntimeError):
    """The client could reach the network, so it is not run."""


def command(port: int, home: Path | None = None) -> list[str]:
    """What goes in front of a client's command line so that it reaches `port` and no more."""
    if sys.platform != "darwin":
        return []
    real = home or Path.home()
    # The sandbox judges a resolved path, so a symlinked home or directory is named both ways.
    paths = [real / name for name in HIDDEN]
    paths = list(dict.fromkeys([*paths, *(path.resolve() for path in paths)]))
    hidden = " ".join(f'(subpath "{path}")' for path in paths)
    with tempfile.NamedTemporaryFile("w", suffix=".sb", delete=False) as profile:
        profile.write(PROFILE.format(port=port, hidden=hidden))
    return ["/usr/bin/sandbox-exec", "-f", profile.name]


def verify(prefix: list[str]) -> None:
    """Fail unless a process started behind `prefix` is refused the way out."""
    tried = subprocess.run([*prefix, sys.executable, "-c", ESCAPE], timeout=30, check=False)
    if tried.returncode != 0:
        raise UnconfinedError(
            "a client started here could reach the network; on Linux, run this inside "
            "`unshare --net` with the loopback interface up"
        )
