#!/usr/bin/env bash
# run_ollama.sh - create and query the tuned model with Ollama.
#
# Usage:
#   ./run_ollama.sh ["your prompt"]
#
# Prereqs in this directory:
#   - qwen2.5-1.5b-instruct-q4_k_m.gguf   (scripts/download_model.sh)
#   - adapter.gguf                        (convert/convert_adapter.sh)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_NAME="${ZCT_MODEL_NAME:-zct-qwen}"
PROMPT="${1:-Summarize the Zero-Cost pipeline in one sentence.}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ERROR: ollama not found. Install: curl -fsSL https://ollama.com/install.sh | sh" >&2
  exit 1
fi

# Start the server if it is not already up.
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "[ollama] starting server in background"
  ollama serve >/tmp/ollama-serve.log 2>&1 &
  for _ in $(seq 1 30); do
    curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

echo "[ollama] creating model '$MODEL_NAME' from Modelfile"
ollama create "$MODEL_NAME" -f "$HERE/Modelfile"

echo "[ollama] prompt: $PROMPT"
ollama run "$MODEL_NAME" "$PROMPT"
