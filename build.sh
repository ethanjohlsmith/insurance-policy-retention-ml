#!/usr/bin/env bash
# Build the GitHub Pages site into docs/.
#   ./build.sh            render the site from the saved outputs/ and export the app
#   ./build.sh --models   also re-run the analysis scripts first (MLR + HGB refits, metrics)
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
if [[ ! -x $PY ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements-build.txt
fi

if [[ "${1:-}" == "--models" ]]; then
  Rscript analysis/01_prepare.R
  $PY analysis/02_hgb.py
fi
Rscript analysis/03_metrics.R

quarto render
.venv/bin/shinylive export app docs/app
touch docs/.nojekyll
echo "Built docs/. Preview with:  $PY -m http.server -d docs 8000"
