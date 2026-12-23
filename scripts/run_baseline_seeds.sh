#!/usr/bin/env bash
# Run baseline in its original environment, with the same effective batch and seeds.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${BASELINE_ENV_DIR:-${ENV_DIR:-$ROOT/.venv}}"
PYTHON="$ENV_DIR/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is missing: $PYTHON. Run: bash \"$ROOT/setup_p40.sh\"" >&2
  exit 1
fi
export TORCH_HOME="${TORCH_HOME:-$ROOT/pretrained/torch}"
for seed in 0 1 2; do
  output="${BASELINE_OUTPUT_DIR:-$ROOT/output/baseline}/seed-$seed"
  if [[ -d "$output" && -n "$(ls -A "$output")" ]]; then
    echo "Use a fresh output directory: $output" >&2
    exit 1
  fi
  "$PYTHON" "$ROOT/run_multimodal_fcmf.py" \
    --data_dir "$ROOT" --image_dir "$ROOT/image/image" \
    --list_aspect Location Food Room Facilities Service Public_area \
    --num_polarity 4 --num_imgs 7 --num_rois 4 \
    --pretrained_model "$ROOT/xlm-roberta-base" --output_dir "$output" \
    --train_batch_size 8 --eval_batch_size 1 --gradient_accumulation_steps 8 \
    --num_train_epochs 8 --learning_rate 3e-5 --warmup_proportion 0.1 \
    --seed "$seed" --do_train --do_eval
done
