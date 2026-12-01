#!/usr/bin/env bash
# One-shot setup on a fresh Ubuntu 24.04 VM: install packages, build llama.cpp,
# download the model, build LayerPager, and check the environment.
#
# Usage: bash setup.sh [--docs]
#   --docs   also install LaTeX and the Python venv for rebuilding the
#            figures, report and slides (scripts/env/setup_docs.sh)
#
# Each step is its own script under scripts/env/ and can be re-run alone.
# Takes about 15 minutes, most of it building llama.cpp. Safe to re-run: the
# model download and finished builds are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

docs=0
for arg in "$@"; do
  case "$arg" in
    --docs) docs=1 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

step() { echo; echo "==== $*"; }

step "1/5 apt packages (scripts/env/setup_vm.sh)"
bash scripts/env/setup_vm.sh

step "2/5 llama.cpp, CPU only (scripts/env/build_llama.sh, ~9 min)"
bash scripts/env/build_llama.sh

step "3/5 model: Qwen2.5-3B-Instruct Q4_K_M, 2.0 GB (scripts/env/get_model.sh)"
bash scripts/env/get_model.sh

step "4/5 LayerPager, baselines, tools and tests (make)"
make

step "5/5 environment check (scripts/env/check_env.sh)"
bash scripts/env/check_env.sh
./build/uffd_check

if [[ $docs == 1 ]]; then
  step "extra: LaTeX and Python venv for figures/report/slides (scripts/env/setup_docs.sh)"
  bash scripts/env/setup_docs.sh
fi

echo
echo "Setup done. Try the 1-minute demo (plain mmap vs LayerPager under a 50% cap):"
echo "  scripts/bench/demo.sh -l 50 -n 16"
