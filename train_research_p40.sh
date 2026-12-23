#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"
RESEARCH_PYTHON="$ENV_DIR/bin/python"
if [[ ! -x "$RESEARCH_PYTHON" ]]; then
  echo "Missing environment Python: $RESEARCH_PYTHON. Run bash setup_p40.sh first." >&2
  exit 1
fi
source "$ROOT/java_env.sh"
configure_research_java
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/pretrained/torch}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec "$RESEARCH_PYTHON" "$ROOT/run_full_research.py" \
  --data_dir "${DATA_DIR:-$ROOT}" \
  --image_dir "${IMAGE_DIR:-$ROOT/image/image}" \
  --model "${PHOBERT_DIR:-$ROOT/phobert-base-v2}" \
  --vncorenlp "${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}" \
  --output_root "${OUTPUT_ROOT:-$ROOT/output/research_p40}" \
  --content "${RESEARCH_CONTENT:-all}" --execute "$@"
