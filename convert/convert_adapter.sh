#!/usr/bin/env bash
# convert_adapter.sh - convert a PEFT LoRA adapter to a GGUF adapter.
#
# Reuses llama.cpp's upstream converter (convert_lora_to_gguf.py); we do not
# reimplement GGUF writing. The resulting adapter.gguf is what Ollama / llama.cpp
# attach at inference time.
#
# Usage:
#   ./convert_adapter.sh [ADAPTER_DIR] [OUT_GGUF] [BASE_MODEL_ID_OR_PATH]
#
# Defaults:
#   ADAPTER_DIR  = ../tuning/out/lora-adapter
#   OUT_GGUF     = ../runtime/adapter.gguf
#   BASE_MODEL   = Qwen/Qwen2.5-1.5B-Instruct  (needed for tensor metadata)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTER_DIR="${1:-$HERE/../tuning/out/lora-adapter}"
OUT_GGUF="${2:-$HERE/../runtime/adapter.gguf}"
BASE_MODEL="${3:-Qwen/Qwen2.5-1.5B-Instruct}"

LLAMA_DIR="${LLAMA_CPP_DIR:-$HERE/../.cache/llama.cpp}"
CONVERTER="$LLAMA_DIR/convert_lora_to_gguf.py"

if [[ ! -d "$ADAPTER_DIR" ]]; then
  echo "ERROR: adapter dir not found: $ADAPTER_DIR" >&2
  echo "Run tuning/train_lora.py first." >&2
  exit 1
fi

if [[ ! -f "$CONVERTER" ]]; then
  mkdir -p "$(dirname "$LLAMA_DIR")"
  # Prefer a shallow git clone; fall back to a tarball download when git is
  # unavailable or blocked (e.g. proxied CI environments).
  if git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR" 2>/dev/null; then
    echo "[convert] cloned llama.cpp via git"
  else
    echo "[convert] git clone unavailable; downloading tarball"
    rm -rf "$LLAMA_DIR"
    tmp="$(mktemp -d)"
    curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/heads/master" \
      -o "$tmp/llama.tar.gz"
    tar -xzf "$tmp/llama.tar.gz" -C "$tmp"
    mv "$tmp"/llama.cpp-* "$LLAMA_DIR"
    rm -rf "$tmp"
  fi
fi

echo "[convert] installing converter requirements (gguf, etc.)"
python3 -m pip install -q -r "$LLAMA_DIR/requirements/requirements-convert_lora_to_gguf.txt" \
  2>/dev/null || python3 -m pip install -q gguf "transformers>=4.44" "torch" "safetensors"

mkdir -p "$(dirname "$OUT_GGUF")"
echo "[convert] converting $ADAPTER_DIR -> $OUT_GGUF (base: $BASE_MODEL)"
# --base-model-id pulls only the base model's *config* from the HF hub (no
# weights needed) to resolve tensor names. Pass a local dir via --base instead
# if you have the base model checked out.
python3 "$CONVERTER" "$ADAPTER_DIR" \
  --base-model-id "$BASE_MODEL" \
  --outfile "$OUT_GGUF" \
  --outtype f16

echo "[convert] done: $OUT_GGUF"
ls -lh "$OUT_GGUF"
