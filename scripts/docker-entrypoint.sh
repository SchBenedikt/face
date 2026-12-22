#!/bin/sh
# Container entrypoint: repair data-volume ownership, then drop privileges.
#
# The application runs as UID 10001 (appuser). Older images ran as root, so a
# volume created by an earlier deployment can contain SQLite/ChromaDB files
# owned by root.  Starting the newer image against such a volume caused
# "read-only database" / permission errors during migration or startup.  This
# script is the only part that runs as root; it fixes ownership in place
# (without deleting any data) and immediately executes the app as appuser.
set -eu

DATA_DIR="${FACE_DATA_DIR:-/app/data}"
APP_USER="${FACE_APP_USER:-appuser}"
APP_UID="${FACE_APP_UID:-10001}"

if [ "$(id -u)" = "0" ]; then
    mkdir -p "$DATA_DIR"

    needs_repair=0
    owner="$(stat -c %u "$DATA_DIR" 2>/dev/null || echo 0)"
    if [ "$owner" != "$APP_UID" ]; then
        needs_repair=1
    elif [ -n "$(find "$DATA_DIR" ! -user "$APP_USER" -print -quit 2>/dev/null || true)" ]; then
        needs_repair=1
    fi

    if [ "$needs_repair" = "1" ]; then
        echo "face-entrypoint: repairing ownership of $DATA_DIR for $APP_USER (UID $APP_UID)" >&2
        if ! chown -R "$APP_USER:$APP_USER" "$DATA_DIR" 2>/dev/null; then
            echo "face-entrypoint: WARNING: could not change ownership of $DATA_DIR; check that the volume is writable and not mounted read-only" >&2
        fi
    fi

    if ! command -v gosu >/dev/null 2>&1; then
        echo "face-entrypoint: ERROR: gosu is missing; refusing to start the app as root" >&2
        exit 1
    fi
    exec gosu "$APP_USER" "$@"
fi

exec "$@"
