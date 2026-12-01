#!/usr/bin/env bash
# Install what rebuilding the figures and slides needs (Ubuntu 24.04):
#   - LaTeX (TikZ, standalone, latexmk) for the report's Figure 1,
#     docs/report/figure1_design.tex
#   - a Python venv at .venv/ with requirements.txt (matplotlib, python-pptx,
#     and the demo-video tools)
# Not needed to build or run LayerPager. The Makefile's figures/slides
# targets use .venv/ automatically when it exists.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[[ $EUID -ne 0 ]] || { echo "Run as your normal user; the script uses sudo where needed." >&2; exit 1; }

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  python3-venv fonts-dejavu-core \
  texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended latexmk

# Ubuntu 24.04 blocks pip installs into the system Python, so use a venv.
python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install --quiet --upgrade pip
"$ROOT/.venv/bin/pip" install --quiet -r "$ROOT/requirements.txt"

echo
echo "Done. Next: make figures   (or make slides, make design-figure)"
