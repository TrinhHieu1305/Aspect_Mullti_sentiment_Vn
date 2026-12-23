#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"
PYTHON="${RESEARCH_PYTHON:-$ENV_DIR/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python: $PYTHON. Set ENV_DIR or RESEARCH_PYTHON." >&2
  exit 1
fi
# Dry runs need neither Java nor a GPU.
if [[ " $* " == *" --execute "* ]]; then
  source "$ROOT/java_env.sh"
  configure_research_java
fi
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec "$PYTHON" "$ROOT/run_VN_SCL_noise_sweep.py" \
  --data_dir "${DATA_DIR:-$ROOT}" \
  --model "${PHOBERT_DIR:-$ROOT/phobert-base-v2}" \
  --vncorenlp "${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}" \
  --output_root "${OUTPUT_ROOT:-$ROOT/output/content1_noise_sweep}" "$@"
