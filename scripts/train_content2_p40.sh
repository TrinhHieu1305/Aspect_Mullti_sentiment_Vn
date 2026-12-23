#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/java_env.sh"
configure_research_java
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/pretrained/torch}"
PYTHON="${ENV_DIR:-$ROOT/.venv}/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing environment Python: $PYTHON" >&2
  exit 1
fi
: "${TEXT_CHECKPOINT:?Set TEXT_CHECKPOINT to the C4 checkpoint of the same seed}"
exec "$PYTHON" "$ROOT/train_content2.py" \
  --data_dir "${DATA_DIR:-$ROOT}" --image_dir "${IMAGE_DIR:-$ROOT/image/image}" \
  --pretrained_model "${PHOBERT_DIR:-$ROOT/phobert-base-v2}" \
  --vncorenlp_dir "${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}" \
  --text_checkpoint "$TEXT_CHECKPOINT" --variant F5 --aspect_attention --require_source_protocol \
  --seed "${SEED:-0}" --epochs "${NUM_TRAIN_EPOCHS:-8}" \
  --output_dir "${OUTPUT_DIR:-$ROOT/output/content2_tcva/TCVA_full/seed-${SEED:-0}}" "$@"
