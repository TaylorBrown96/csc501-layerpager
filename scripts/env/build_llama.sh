#!/usr/bin/env bash
# Build llama.cpp (CPU only) from the third_party/llama.cpp submodule.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp"

if [[ ! -f "$LLAMA/CMakeLists.txt" ]]; then
  echo "Fetching llama.cpp submodule"
  git -C "$ROOT" submodule update --init --depth 1 third_party/llama.cpp
fi

cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$LLAMA/build" -j"$(nproc)"

echo
echo "llama.cpp commit: $(git -C "$LLAMA" rev-parse --short HEAD)   (record this in docs/experiment-plan.md)"
echo "Binaries are in third_party/llama.cpp/build/bin/:"
ls "$LLAMA/build/bin" | grep -E '^llama-(cli|bench|simple|run)$' || true
