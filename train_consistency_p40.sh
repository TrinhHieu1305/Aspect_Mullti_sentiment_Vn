#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"
PYTHON="$ENV_DIR/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is missing: $PYTHON. Run: bash \"$ROOT/setup_p40.sh\"" >&2
  exit 1
fi
source "$ROOT/java_env.sh"
configure_research_java
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
"$PYTHON" "$ROOT/run_text_only.py" \
  --data_dir "${DATA_DIR:-$ROOT}" \
  --pretrained_model "${PRETRAINED_MODEL:-$ROOT/phobert-base-v2}" \
  --vncorenlp_dir "${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}" \
  --text_cache_dir "${TEXT_CACHE_DIR:-$ROOT/cache/consistency_text}" \
  --output_dir "${OUTPUT_DIR:-$ROOT/output/phobert-consistency/seed-${SEED:-0}}" \
  --label_field "${LABEL_FIELD:-text_label}" \
  --noise_normalization "${NOISE_NORMALIZATION:-rules_v3}" \
  --pair_strategy "${PAIR_STRATEGY:-normalized_surface}" \
  --empty_pair_policy "${EMPTY_PAIR_POLICY:-error}" --min_effective_pair_ratio "${MIN_EFFECTIVE_PAIR_RATIO:-0.0}" \
  --consistency_learning --consistency_weight "${CONSISTENCY_WEIGHT:-1.0}" \
  --consistency_temperature "${CONSISTENCY_TEMPERATURE:-1.0}" \
  --noise_probability "${NOISE_PROBABILITY:-0.5}" --noise_severity "${NOISE_SEVERITY:-0.3}" \
  --train_batch_size "${TRAIN_BATCH_SIZE:-8}" --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}" \
  --eval_batch_size "${EVAL_BATCH_SIZE:-1}" --num_train_epochs "${NUM_TRAIN_EPOCHS:-8}" \
  --seed "${SEED:-0}" --do_train --do_eval "$@"
