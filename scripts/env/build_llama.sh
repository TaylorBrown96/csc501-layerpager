#!/usr/bin/env bash
# Build llama.cpp (CPU only) from the third_party/llama.cpp submodule, at the
# commit every result was measured with (8ca4060b7).
#
# Works from a `git clone` with or without --recurse-submodules, and from a
# downloaded zip of this repo (no .git): then it clones llama.cpp directly
# and checks out the same commit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp"
LLAMA_URL="https://github.com/ggml-org/llama.cpp.git"
LLAMA_COMMIT="8ca4060b7"

if [[ ! -f "$LLAMA/CMakeLists.txt" ]]; then
  if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    echo "Fetching the llama.cpp submodule"
    git -C "$ROOT" submodule update --init --depth 1 third_party/llama.cpp
  else
    echo "No .git here (zip download?): cloning llama.cpp at $LLAMA_COMMIT"
    rmdir "$LLAMA" 2>/dev/null || true
    git clone --filter=blob:none "$LLAMA_URL" "$LLAMA"
    git -C "$LLAMA" checkout --quiet "$LLAMA_COMMIT"
  fi
fi

cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$LLAMA/build" -j"$(nproc)"

echo
echo "llama.cpp commit: $(git -C "$LLAMA" rev-parse --short HEAD)   (the results used $LLAMA_COMMIT)"
bin="$LLAMA/build/bin/llama-completion"
[[ -x "$bin" ]] || { echo "error: $bin was not built" >&2; exit 1; }
echo "Built $bin"
