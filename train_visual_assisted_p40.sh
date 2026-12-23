#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FUSION_MODE=text_assisted
export LABEL_FIELD="${LABEL_FIELD:-text_label}"
export OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output/phobert-visual-assisted-${LABEL_FIELD}/seed-${SEED:-0}}"
exec bash "$ROOT/train_seed0_p40.sh"
