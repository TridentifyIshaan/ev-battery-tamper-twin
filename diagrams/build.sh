#!/bin/sh
# Rebuild the diagram set.
#
#   1. make_diagrams.py  ->  diagrams/svg/*.svg  +  diagrams/print.html
#   2. headless Chrome   ->  diagrams/*.png      (2x, the published artefacts)
#   3. build_docx.js     ->  diagrams/architecture-sheets.docx   (if docx is installed)
#
# The SVGs under svg/ are build intermediates and are gitignored — the PNGs
# are what the repository and the Word document carry.
#
# Run from anywhere:  sh diagrams/build.sh
set -e
D=$(cd "$(dirname "$0")" && pwd)
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

echo "vector:"
python3 "$D/make_diagrams.py"

echo "png:"
[ -x "$CHROME" ] || { echo "  ! Google Chrome not found — skipping PNG step"; exit 1; }
for f in "$D"/svg/*.svg; do
  b=$(basename "$f" .svg)
  h=$(sed -n 's/.*viewBox="0 0 [0-9]* \([0-9]*\)".*/\1/p' "$f" | head -1)
  "$CHROME" --headless --disable-gpu --hide-scrollbars \
    --force-device-scale-factor=2 --window-size=1400,"$h" \
    --default-background-color=ffffff \
    --screenshot="$D/$b.png" "file://$f" >/dev/null 2>&1
  echo "  $b.png"
done

echo "docx:"
if [ -d "$D/node_modules/docx" ]; then
  node "$D/build_docx.js" "$D" "$D/architecture-sheets.docx"
else
  echo "  ! skipped — run 'cd diagrams && npm install docx' first"
fi
