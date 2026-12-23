#!/bin/sh
# Run a command on Linux in a network namespace that holds a loopback interface and nothing
# else, as the calling user: what CI puts around a client under test (see guard.py). The
# caller's configuration directories and credential files are covered too, in a mount
# namespace: they read as empty or not at all, and cannot be written. They are looked for in
# the home directory of the caller's account, and in $HOME when that is another; one that does
# not exist is not covered. The command cannot gain privileges again, so it cannot use sudo.
#
#     tools/confine.sh .venv/bin/python tools/litellm_matrix.py run --out runs --target ai-sdk
#
# It needs passwordless sudo, unshare, ip, mount, getent and setpriv. Nothing can be installed or downloaded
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
set -- "${HOME-}" "$@"
exec sudo unshare --net --mount -- sh -c '
    set -e
    ip link set lo up
    given=$1
    shift
    # From the account, not from $HOME, which may be unset or point elsewhere.
    home=$(getent passwd "$SUDO_UID" | cut -d: -f6)
    if [ -z "$home" ]; then
        echo "confine.sh: no home directory for user $SUDO_UID, so nothing is run" >&2
        exit 1
    fi
    cover() {
        for name in .claude .claude.json .codex .config .aws .ssh .netrc .npmrc; do
            if [ -d "$1/$name" ]; then
                mount -t tmpfs -o ro,mode=000 tmpfs "$1/$name"
            elif [ -e "$1/$name" ]; then
                # A file of root with no permission bits, over the real one.
                empty=$(mktemp)
                chmod 000 "$empty"
                mount --bind "$empty" "$1/$name"
                rm "$empty"
            fi
        done
    }
    cover "$home"
    if [ -n "$given" ] && [ "$given" != "$home" ]; then
        cover "$given"
    fi
    exec setpriv --no-new-privs --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups -- env "$@"
' confine "$@"
