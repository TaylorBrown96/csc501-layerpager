#!/usr/bin/env bash
# Download a test model into models/ and print what to record for the experiments.
#
# Usage:
#   scripts/env/get_model.sh --list        show the options
#   scripts/env/get_model.sh               download the default (qwen2.5-3b)
#   scripts/env/get_model.sh qwen2.5-1.5b  download a specific one
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/models"
mkdir -p "$DEST"

# name | file | url | sha256 (blank = not pinned) | note
MODELS=(
"qwen2.5-3b|qwen2.5-3b-instruct-q4_k_m.gguf|https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf|626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d|2.0 GiB, 36 layers. Main model (default)"
"qwen2.5-1.5b|qwen2.5-1.5b-instruct-q4_k_m.gguf|https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf|6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e|1.0 GiB, 28 layers. Fast dev testing, second model for the two-model stretch"
"llama3.2-3b|Llama-3.2-3B-Instruct-Q4_K_M.gguf|https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf||1.9 GiB, 28 layers. Alternative main model"
)

if [[ "${1:-}" == "--list" || "${1:-}" == "-h" ]]; then
  echo "Available models (all 4-bit Q4_K_M GGUF):"
  for m in "${MODELS[@]}"; do
    IFS='|' read -r name _ _ _ note <<<"$m"
    printf '  %-14s %s\n' "$name" "$note"
  done
  exit 0
fi

want="${1:-qwen2.5-3b}"
entry=""
for m in "${MODELS[@]}"; do [[ "${m%%|*}" == "$want" ]] && entry="$m"; done
[[ -n "$entry" ]] || { echo "Unknown model '$want'. Try --list" >&2; exit 1; }
IFS='|' read -r name file url sha note <<<"$entry"
out="$DEST/$file"

if [[ -f "$out" ]]; then
  echo "Already downloaded: $out"
else
  echo "Downloading $name ($note)"
  curl -L --fail -C - -o "$out.part" "$url"
  mv "$out.part" "$out"
fi

actual="$(sha256sum "$out" | cut -d' ' -f1)"
if [[ -n "$sha" ]]; then
  if [[ "$actual" == "$sha" ]]; then echo "sha256 OK"
  else echo "sha256 MISMATCH (expected $sha). Delete $out and retry." >&2; exit 1; fi
fi

size=$(stat -c %s "$out")
mib() { echo $(( $1 / 1048576 )); }
echo
echo "Record this in docs/experiment-plan.md:"
echo "  model:   $name"
echo "  file:    $file"
echo "  source:  $url"
echo "  size:    $size bytes ($(mib "$size") MiB)"
echo "  sha256:  $actual"
echo "  memory limits (of file size):"
for pct in 25 50 75; do
  b=$(( size * pct / 100 ))
  echo "    ${pct}%: $b bytes ($(mib "$b") MiB)"
done
