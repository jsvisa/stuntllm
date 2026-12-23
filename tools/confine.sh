#!/bin/sh
# Run a command on Linux in a network namespace that holds a loopback interface and nothing
# else, as the calling user: what CI puts around a client under test (see guard.py).
#
#     tools/confine.sh .venv/bin/python tools/litellm_matrix.py run --out runs --target ai-sdk
#
# It needs passwordless sudo, unshare, ip and setpriv. Nothing can be installed or downloaded
# inside, so whatever the command needs is fetched before.
set -eu
exec sudo -E unshare --net -- sh -c '
    ip link set lo up
    path=$1
    shift
    exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups -- env PATH="$path" "$@"
' confine "$PATH" "$@"
