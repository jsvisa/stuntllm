#!/bin/sh
# Run a command on Linux in a network namespace that holds a loopback interface and nothing
# else, as the calling user: what CI puts around a client under test (see guard.py).
#
#     tools/confine.sh .venv/bin/python tools/litellm_matrix.py run --out runs --target ai-sdk
#
# It needs passwordless sudo, unshare, ip and setpriv. Nothing can be installed or downloaded
# inside, so whatever the command needs is fetched before.
#
# sudo resets the environment, and sudo-rs ignores `sudo -E`, so what the command needs of the
# caller's is named here and handed over as arguments to `env`: where the caller's tools and
# caches are, and the commit a run is recorded with. Nothing secret belongs on this list,
# since arguments can be read by every user of the machine.
set -eu
for name in PATH HOME GOPATH GOCACHE GOMODCACHE GOTOOLCHAIN GITHUB_SHA; do
    eval "given=\${$name+yes}"
    if [ "$given" = yes ]; then
        eval "value=\$$name"
        set -- "$name=$value" "$@"
    fi
done
exec sudo unshare --net -- sh -c '
    ip link set lo up
    exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups -- env "$@"
' confine "$@"
