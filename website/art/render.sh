#!/usr/bin/env bash
# Redraw the PNGs from the SVG logo. Run from this folder.
set -euo pipefail
cd "$(dirname "$0")"
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
tmp=$(mktemp -d)
shot() { "$chrome" --headless --disable-gpu --user-data-dir="$tmp" --hide-scrollbars --default-background-color=00000000 --force-device-scale-factor=1 --window-size="$2" --screenshot="$PWD/../public/$3" "file://$PWD/$1" >/dev/null 2>&1; }
shot og.html 1200,630 og.png
# Chrome will not make a window this small, so draw large and shrink.
shot icon.html 512,512 icon-180.png
sips -z 180 180 ../public/icon-180.png >/dev/null
cp ../public/icon-180.png ../public/icon-32.png
sips -z 32 32 ../public/icon-32.png >/dev/null
