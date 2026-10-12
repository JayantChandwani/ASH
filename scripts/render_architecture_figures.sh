#!/usr/bin/env bash
# Render figures/fig_arch_{old,new}.svg to 2x PNGs via headless Chrome.
# The PNG size is read from each SVG's width/height (rendered at 2x).
# Usage: bash scripts/render_architecture_figures.sh
set -euo pipefail
cd "$(dirname "$0")/.."

for n in old new; do
  svg="figures/fig_arch_${n}.svg"
  html="/tmp/opencode/render_arch_${n}.html"
  png="figures/fig_arch_${n}.png"
  w=$(grep -o 'width="[0-9]*"' "$svg" | head -1 | grep -o '[0-9]*')
  h=$(grep -o 'height="[0-9]*"' "$svg" | head -1 | grep -o '[0-9]*')
  pw=$((w * 2)); ph=$((h * 2))
  cat > "$html" <<EOF
<html><body style="margin:0">
<img src="file://$(pwd)/${svg}" style="display:block;width:${pw}px;height:${ph}px">
</body></html>
EOF
  google-chrome --headless=new --no-sandbox --disable-gpu --hide-scrollbars \
    --window-size="${pw},${ph}" --default-background-color=FFFFFFFF \
    --screenshot="$(pwd)/${png}" "file://${html}" >/dev/null 2>&1
  echo "wrote ${png} (${pw}x${ph})"
done
