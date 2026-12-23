#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT}"
IMAGE_DIR="${IMAGE_DIR:-$ROOT/image/image}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output/seed-0-phobert-resnet-fcmf}"
PRETRAINED_MODEL="${PRETRAINED_MODEL:-$ROOT/phobert-base-v2}"
VNCORENLP_DIR="${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}"
TEXT_CACHE_DIR="${TEXT_CACHE_DIR:-$ROOT/cache/phobert_resnet_text}"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"
PYTHON="$ENV_DIR/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is missing: $PYTHON. Run: bash \"$ROOT/setup_p40.sh\"" >&2
  exit 1
fi
source "$ROOT/java_env.sh"
configure_research_java
export PYTHONUNBUFFERED=1

# Chạy offline hoàn toàn, không gọi HuggingFace
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Prefer the packaged ResNet checkpoint on servers without external access.
# Keep an explicitly configured TORCH_HOME unchanged.
if [[ -z "${TORCH_HOME:-}" && -f "$ROOT/pretrained/torch/hub/checkpoints/resnet152-f82ba261.pth" ]]; then
  export TORCH_HOME="$ROOT/pretrained/torch"
fi

if [[ ! -d "$PRETRAINED_MODEL" ]]; then
  echo "Pretrained model directory not found: $PRETRAINED_MODEL" >&2
  exit 1
fi
if [[ ! -f "$PRETRAINED_MODEL/config.json" ]]; then
  echo "Missing config.json in $PRETRAINED_MODEL" >&2
  exit 1
fi
if [[ ! -f "$PRETRAINED_MODEL/model.safetensors" && ! -f "$PRETRAINED_MODEL/pytorch_model.bin" && ! -f "$PRETRAINED_MODEL/model.safetensors.index.json" && ! -f "$PRETRAINED_MODEL/pytorch_model.bin.index.json" ]]; then
  echo "Missing model weights in $PRETRAINED_MODEL. See $ROOT/docs/history/OFFLINE_MODELS.md" >&2
  exit 1
fi
if [[ ! -f "$PRETRAINED_MODEL/bpe.codes" || ! -f "$PRETRAINED_MODEL/vocab.txt" ]]; then
  echo "Missing PhoBERT tokenizer files (bpe.codes and vocab.txt) in $PRETRAINED_MODEL" >&2
  exit 1
fi

PRECISION="${PRECISION:-fp32}"
PRECISION_ARGS=()
AUGMENT_ARGS=()
if [[ "${NOISE_AUGMENTATION:-0}" == 1 ]]; then
  AUGMENT_ARGS+=(--noise_augmentation --noise_probability "${NOISE_PROBABILITY:-0.3}" --noise_severity "${NOISE_SEVERITY:-0.15}")
fi
case "$PRECISION" in
  fp32) ;;
  fp16) PRECISION_ARGS+=(--fp16) ;;
  *) echo "PRECISION must be fp32 or fp16" >&2; exit 1 ;;
esac

"$PYTHON" -c 'import importlib.util; assert importlib.util.find_spec("py_vncorenlp") is not None, "Install requirements-phobert-resnet.txt in the training environment"'
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c 'import sys; from phobert_common.local_assets import validate_model_folder; validate_model_folder(sys.argv[1], "text"); validate_model_folder(sys.argv[2], "vncorenlp")' "$PRETRAINED_MODEL" "$VNCORENLP_DIR"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable; run setup_p40.sh"'
"$PYTHON" "$ROOT/check_data.py" --data-dir "$DATA_DIR" --image-dir "$IMAGE_DIR" --verify-images
mkdir -p "$OUTPUT_DIR"

"$PYTHON" "$ROOT/run_multimodal_fcmf.py" \
  --data_dir "$DATA_DIR" \
  --image_dir "$IMAGE_DIR" \
  --list_aspect Location Food Room Facilities Service Public_area \
  --num_polarity 4 --num_imgs 7 --num_rois 4 \
  --text_encoder phobert \
  --label_field "${LABEL_FIELD:-text_img_label}" \
  --fusion_mode "${FUSION_MODE:-baseline}" --noise_normalization "${NOISE_NORMALIZATION:-off}" \
  --pretrained_model "$PRETRAINED_MODEL" \
  --vncorenlp_dir "$VNCORENLP_DIR" \
  --text_cache_dir "$TEXT_CACHE_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --train_batch_size "${TRAIN_BATCH_SIZE:-8}" --eval_batch_size "${EVAL_BATCH_SIZE:-1}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-8}" --learning_rate 3e-5 \
  --warmup_proportion 0.1 --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}" \
  --seed "${SEED:-0}" --do_train --do_eval "${PRECISION_ARGS[@]}" "${AUGMENT_ARGS[@]}"
