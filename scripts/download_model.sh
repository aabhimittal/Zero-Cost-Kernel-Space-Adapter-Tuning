#!/usr/bin/env bash
# download_model.sh - fetch the base GGUF model for CPU inference with Ollama.
#
# Downloads a Q4_K_M quantization of Qwen2.5-1.5B-Instruct into runtime/.
# Q4_K_M is the recommended size/speed/quality balance for CPU.
#
# Usage:
#   ./download_model.sh
#
# Env overrides:
#   GGUF_REPO  (default: Qwen/Qwen2.5-1.5B-Instruct-GGUF)
#   GGUF_FILE  (default: qwen2.5-1.5b-instruct-q4_k_m.gguf)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/../runtime"
GGUF_REPO="${GGUF_REPO:-Qwen/Qwen2.5-1.5B-Instruct-GGUF}"
GGUF_FILE="${GGUF_FILE:-qwen2.5-1.5b-instruct-q4_k_m.gguf}"

mkdir -p "$DEST"

if [[ -f "$DEST/$GGUF_FILE" ]]; then
  echo "[download] already present: $DEST/$GGUF_FILE"
  exit 0
fi

echo "[download] fetching $GGUF_REPO / $GGUF_FILE"
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$GGUF_REPO" "$GGUF_FILE" \
    --local-dir "$DEST" --local-dir-use-symlinks False
else
  python3 - "$GGUF_REPO" "$GGUF_FILE" "$DEST" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo, fname, dest = sys.argv[1:4]
path = hf_hub_download(repo_id=repo, filename=fname, local_dir=dest,
                       local_dir_use_symlinks=False)
print("downloaded:", path)
PY
fi

echo "[download] done:"
ls -lh "$DEST/$GGUF_FILE"
