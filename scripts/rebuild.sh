#!/bin/bash
# Rebuilds scores, tables, plot data, macros, figures and the article from the saved predictions. The logs are not needed.
# Usage: scripts/rebuild.sh [data folder]
set -e; cd "$(dirname "$0")/.."; D=${1:-data/none}
python scripts/evaluate.py "$D" > /dev/null
python scripts/score_secondary.py "$D"
python scripts/plot_data.py "$D" > /dev/null
python scripts/make_macros.py "$D"
python scripts/make_tables.py > /dev/null
if command -v pdflatex > /dev/null; then
  for f in paper/build/Figure_*.tex; do paper/fig.sh 100 "$(basename "$f" .tex)"; done
  [ -d paper/src ] || exit 0                         # the text of the article is not part of the public repository
  python scripts/assemble.py && cd paper/build && d=WEAVER_manuscript && { pdflatex -interaction=batchmode $d > /dev/null; bibtex -terse $d || true; pdflatex -interaction=batchmode $d > /dev/null; pdflatex -interaction=batchmode $d > /dev/null; ls -la $d.pdf; }
fi
