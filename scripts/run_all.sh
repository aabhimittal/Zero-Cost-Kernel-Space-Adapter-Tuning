#!/usr/bin/env bash
# run_all.sh - end-to-end orchestration of the Zero-Cost pipeline.
#
# Each stage is best-effort: a failure (e.g. a constrained download) is reported
# and the pipeline continues so you still get a working demo of the rest.
#
# Usage:
#   ./run_all.sh                 # full pipeline, default model
#   ZCT_SMOKE=1 ./run_all.sh     # fast smoke test (tiny model, few steps)
#
# Env:
#   ZCT_SMOKE=1      use the 0.5B fallback model and --max-steps 5
#   ZCT_SKIP_OLLAMA  skip the Ollama stage
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$HERE/.."
SMOKE="${ZCT_SMOKE:-0}"

step() { echo; echo "============================================================"; \
         echo ">>> $*"; echo "============================================================"; }

step "1/8 HugePages (best-effort)"
bash "$HERE/setup_hugepages.sh" || echo "hugepages step skipped"

step "2/8 Build userspace ops library + verify kernel/userspace parity"
make -C "$ROOT/userspace" || echo "userspace build failed"
python3 "$ROOT/userspace/test_parity.py" || echo "parity suite FAILED"

step "3/8 Zero-copy bridge demo"
python3 "$ROOT/userspace/zct_shm.py" || echo "zct_shm self-test failed"
python3 "$ROOT/userspace/bench_copy.py" || echo "bench skipped"

step "4/8 Measure what huge pages actually buy here"
bash "$HERE/measure_tlb.sh" 256 4 || echo "TLB measurement skipped"

step "5/8 LoRA training (CPU)"
TRAIN_ARGS=(--use-zct-shm)
if [[ "$SMOKE" == "1" ]]; then
  TRAIN_ARGS+=(--use-fallback-model --max-steps 5)
fi
python3 "$ROOT/tuning/train_lora.py" "${TRAIN_ARGS[@]}" \
  || { echo "training failed; aborting downstream stages"; exit 1; }

step "6/8 Convert adapter -> GGUF"
BASE_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
[[ "$SMOKE" == "1" ]] && BASE_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
bash "$ROOT/convert/convert_adapter.sh" "" "" "$BASE_MODEL" \
  || echo "conversion failed (continuing)"

step "7/8 Download base GGUF"
if [[ "$SMOKE" == "1" ]]; then
  GGUF_REPO="Qwen/Qwen2.5-0.5B-Instruct-GGUF" \
  GGUF_FILE="qwen2.5-0.5b-instruct-q4_k_m.gguf" \
    bash "$ROOT/scripts/download_model.sh" || echo "download failed (continuing)"
else
  bash "$ROOT/scripts/download_model.sh" || echo "download failed (continuing)"
fi

step "8/8 Ollama serve + prompt"
if [[ "${ZCT_SKIP_OLLAMA:-0}" == "1" ]]; then
  echo "skipped (ZCT_SKIP_OLLAMA=1)"
else
  bash "$ROOT/runtime/run_ollama.sh" || echo "ollama stage skipped"
fi

echo; echo "run_all.sh complete."
