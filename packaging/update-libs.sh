#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
WORK="$ROOT/build/update-libs"
NEW_LIBS="$WORK/pylibs"
BACKUP="$ROOT/pylibs.previous"

rm -rf "$WORK"
mkdir -p "$NEW_LIBS"

if ! "$PYTHON" -m pip install \
    --disable-pip-version-check \
    --no-cache-dir \
    --no-compile \
    --only-binary=:all: \
    --target "$NEW_LIBS" \
    --upgrade \
    -r "$ROOT/requirements.txt" \
    "$@"; then
    rm -rf "$WORK"
    exit 1
fi

rm -rf "$BACKUP"
if [ -d "$ROOT/pylibs" ]; then
    mv "$ROOT/pylibs" "$BACKUP"
fi
if mv "$NEW_LIBS" "$ROOT/pylibs"; then
    rm -rf "$BACKUP"
else
    if [ -d "$BACKUP" ]; then
        mv "$BACKUP" "$ROOT/pylibs"
    fi
    rm -rf "$WORK"
    exit 1
fi
rm -rf "$WORK"
printf 'Updated %s from %s\n' "$ROOT/pylibs" "$ROOT/requirements.txt"
