#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OUTPUT_ROOT="$PWD/output/noise_official_v2"
export RESEARCH_PYTHON="${RESEARCH_PYTHON:-${ENV_DIR:-$PWD/.venv}/bin/python}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
args=(--epochs 8 --seeds 0 1 2)
case "${1:-}" in
  "") exec bash train_VN_SCL_noise_sweep.sh "${args[@]}" ;;
  --execute|--resume) args+=(--execute) ;;
  *) echo 'Use --execute or --resume' >&2; exit 2 ;;
esac
if [[ "$1" == --resume ]]; then args+=(--resume); fi
bash train_VN_SCL_noise_sweep.sh "${args[@]}"
source java_env.sh
configure_research_java
exec "$RESEARCH_PYTHON" -m scripts.confirm_noise "$1"
