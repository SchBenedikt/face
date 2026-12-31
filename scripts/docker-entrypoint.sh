#!/bin/sh
# One data-volume owner at a time; first start migrates old root-owned data.
set -eu

DATA_DIR="${FACE_DATA_DIR:-/app/data}"
APP_USER="${FACE_APP_USER:-appuser}"
APP_UID="${FACE_APP_UID:-10001}"
export DEEPFACE_HOME="${DEEPFACE_HOME:-$DATA_DIR/model-cache}"

# Keep downloaded weights in persistent app data across container recreation.
# An administrator's external override should be pre-provisioned separately.
umask 077
mkdir -p "$DATA_DIR"
LOCK="$DATA_DIR/.face-runtime.lock"

if [ "$(id -u)" = "0" ]; then
    # Refuse symlink roots/lock files. Lock before modifying ownership to avoid
    # allowing UI and API containers to write a shared embedded ChromaDB.
    if [ -L "$DATA_DIR" ] || [ -L "$LOCK" ]; then
        echo "face-entrypoint: refusing a symlink data root or lock file" >&2
        exit 1
    fi
    touch "$LOCK"
    chown -h "$APP_USER:$APP_USER" "$LOCK"
    chmod 600 "$LOCK"
    exec 9>"$LOCK"
    if ! flock -n -x 9; then
        echo "face-entrypoint: another Face container is already using this data volume" >&2
        exit 1
    fi
    for folder in "$DATA_DIR/model-cache" "$DATA_DIR/model-cache/.deepface" "$DATA_DIR/model-cache/.deepface/weights"; do
        if [ -L "$folder" ]; then
            echo "face-entrypoint: refusing a symlink model-cache directory" >&2
            exit 1
        fi
        mkdir -p "$folder"
        chown -h "$APP_USER:$APP_USER" "$folder"
    done
    MARKER="$DATA_DIR/.face-owner-v1"
    if [ -L "$MARKER" ]; then
        echo "face-entrypoint: refusing a symlink ownership marker" >&2
        exit 1
    fi
    owner="$(stat -c %u "$DATA_DIR" 2>/dev/null || echo 0)"
    if [ "$owner" != "$APP_UID" ] || [ ! -f "$MARKER" ] || [ "${FACE_REPAIR_OWNERSHIP:-auto}" = "always" ]; then
        echo "face-entrypoint: repairing ownership of data volume for UID $APP_UID" >&2
        find "$DATA_DIR" -xdev ! -user "$APP_USER" -exec chown -h "$APP_USER:$APP_USER" {} +
        touch "$MARKER"
        chown -h "$APP_USER:$APP_USER" "$MARKER"
    fi
    if ! command -v gosu >/dev/null 2>&1; then
        echo "face-entrypoint: gosu missing; refusing to run as root" >&2
        exit 1
    fi
    # FD 9 remains open in the app process, maintaining the volume lock.
    exec gosu "$APP_USER" "$@"
fi

if [ -L "$DATA_DIR" ] || [ -L "$LOCK" ]; then
    echo "face-entrypoint: refusing a symlink data root or lock file" >&2
    exit 1
fi
mkdir -p "$DATA_DIR/model-cache/.deepface/weights"
exec flock -n -x --no-fork "$LOCK" "$@"
