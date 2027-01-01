#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VERSION=${1:-$(cat "$ROOT/VERSION")}

if [ "$(uname -m)" != "x86_64" ]; then
    echo "error: the bundled pylibs contain x86-64 native modules" >&2
    exit 1
fi

ARCH=amd64
STAGE="$ROOT/build/deb/censure-animes_${VERSION}_${ARCH}"
OUTPUT="$ROOT/build/censure-animes_${VERSION}_${ARCH}.deb"
INSTALL_DIR="$STAGE/opt/censure-animes"

rm -rf "$STAGE"
mkdir -p "$STAGE/DEBIAN" "$INSTALL_DIR"

for path in detect_cuts.py pylibs models README.md LICENSE VERSION whisper-model.json; do
    if [ -e "$ROOT/$path" ]; then
        cp -a "$ROOT/$path" "$INSTALL_DIR/"
    fi
done

find "$INSTALL_DIR" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$INSTALL_DIR" -type f \( -name '*.pyc' -o -name '*.pyo' -o -name '*.lock' \) -delete
find "$INSTALL_DIR" -type d -name .locks -prune -exec rm -rf {} +
chmod 755 "$INSTALL_DIR/detect_cuts.py"

INSTALLED_SIZE=$(du -sk "$INSTALL_DIR" | awk '{print $1}')
cat > "$STAGE/DEBIAN/control" <<EOF
Package: censure-animes
Version: $VERSION
Section: video
Priority: optional
Architecture: $ARCH
Maintainer: pdulvp <pdulvp@laposte.net>
Depends: python3 (>= 3.13), python3 (<< 3.14), ffmpeg
Installed-Size: $INSTALLED_SIZE
Description: undubbed splice (censor) detection for anime videos
 Finds segments where the French dub contains the original Japanese audio
 and writes JSON/XSPF cutlists. Python libraries and the faster-whisper
 model are bundled under /opt/censure-animes; no pip installation is needed.
EOF

dpkg-deb -Z gzip -z 1 --build --root-owner-group "$STAGE" "$OUTPUT"
printf 'Built %s\n' "$OUTPUT"
