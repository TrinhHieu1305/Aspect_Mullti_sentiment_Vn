#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"
PYTHON="$ENV_DIR/bin/python"
DATA_DIR="${DATA_DIR:-$ROOT}"
IMAGE_DIR="${IMAGE_DIR:-$ROOT/image/image}"
PHOBERT_MODEL="${PHOBERT_MODEL:-$ROOT/phobert-base-v2}"
XLMR_MODEL="${XLMR_MODEL:-$ROOT/xlm-roberta-base}"
VNCORENLP_DIR="${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/output/baselines}"
SEED="${SEED:-0}"
KIND="${1:-text_only}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
if [[ -z "${TORCH_HOME:-}" && -f "$ROOT/pretrained/torch/hub/checkpoints/resnet152-f82ba261.pth" ]]; then
  export TORCH_HOME="$ROOT/pretrained/torch"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing environment: $PYTHON; run bash \"$ROOT/setup_p40.sh\"" >&2
  exit 1
fi
if [[ "$KIND" == text_only || "$KIND" == phobert ]]; then
  source "$ROOT/java_env.sh"
  configure_research_java
fi
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
mkdir -p "$OUTPUT_ROOT/logs"
case "$KIND" in
  text_only)
    "$PYTHON" "$ROOT/run_text_only.py" \
      --data_dir "$DATA_DIR" --pretrained_model "$PHOBERT_MODEL" \
      --vncorenlp_dir "$VNCORENLP_DIR" --text_cache_dir "$ROOT/cache/text_only" \
      --output_dir "$OUTPUT_ROOT/text_only-${LABEL_FIELD:-text_label}/seed-$SEED" \
      --label_field "${LABEL_FIELD:-text_label}" --noise_normalization off \
      --train_batch_size 8 --gradient_accumulation_steps 8 --eval_batch_size 1 \
      --num_train_epochs "${NUM_TRAIN_EPOCHS:-8}" --seed "$SEED" --do_train --do_eval \
      2>&1 | tee "$OUTPUT_ROOT/logs/text_only-${LABEL_FIELD:-text_label}-seed-$SEED.log"
    ;;
  phobert)
    PRETRAINED_MODEL="$PHOBERT_MODEL" DATA_DIR="$DATA_DIR" IMAGE_DIR="$IMAGE_DIR" \
      OUTPUT_DIR="$OUTPUT_ROOT/phobert_fcmf/seed-$SEED" SEED="$SEED" \
      FUSION_MODE=baseline NOISE_NORMALIZATION=off NOISE_AUGMENTATION=0 \
      bash "$ROOT/train_seed0_p40.sh" 2>&1 | tee "$OUTPUT_ROOT/logs/phobert_fcmf-seed-$SEED.log"
    ;;
  xlmr)
    "$PYTHON" "$ROOT/check_data.py" --data-dir "$DATA_DIR" --image-dir "$IMAGE_DIR" --verify-images
    "$PYTHON" "$ROOT/run_multimodal_fcmf.py" --data_dir "$DATA_DIR" --image_dir "$IMAGE_DIR" \
      --pretrained_model "$XLMR_MODEL" --text_encoder xlm-roberta --fusion_mode baseline \
      --noise_normalization off --output_dir "$OUTPUT_ROOT/xlmr_fcmf/seed-$SEED" \
      --num_imgs 7 --num_rois 4 --num_polarity 4 --train_batch_size 8 \
      --gradient_accumulation_steps 8 --eval_batch_size 1 --learning_rate 3e-5 \
      --warmup_proportion 0.1 --num_train_epochs "${NUM_TRAIN_EPOCHS:-8}" \
      --seed "$SEED" --do_train --do_eval 2>&1 | tee "$OUTPUT_ROOT/logs/xlmr_fcmf-seed-$SEED.log"
    ;;
  *) echo "Usage: bash train_baselines_p40.sh [text_only|phobert|xlmr]" >&2; exit 1 ;;
esac
