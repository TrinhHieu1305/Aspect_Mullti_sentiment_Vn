#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON_BIN:-${ENV_DIR:-$ROOT/.venv}/bin/python}"
SEED="${SEED:-0}"
FUSION_MODE="${FUSION_MODE:-baseline}"
CONSISTENCY_WEIGHT="${CONSISTENCY_WEIGHT:-0}"
MODALITY_DROPOUT_PROB="${MODALITY_DROPOUT_PROB:-0.15}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export TORCH_HOME="${TORCH_HOME:-$ROOT/pretrained/torch}"
MODEL="${PRETRAINED_MODEL:-$ROOT/phobert-base-v2}"
VNC="${VNCORENLP_DIR:-$ROOT/VnCoreNLP-master}"
OUT="${OUTPUT_DIR:-$ROOT/output/phobert-resnet-seed-$SEED}"
NOISE_MODE="${NOISE_NORMALIZATION:-off}"
PRECISION_ARGS=()
case "${PRECISION:-fp32}" in
  fp32) ;;
  fp16) PRECISION_ARGS+=(--fp16) ;;
  *) echo "PRECISION must be fp32 or fp16" >&2; exit 1 ;;
esac
case "$NOISE_MODE" in
  off|rules_v3) ;;
  *) echo "Use NOISE_NORMALIZATION=off or rules_v3; v1/v2 require retraining with v3." >&2; exit 1 ;;
esac
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is missing: $PYTHON. Run bash \"$ROOT/setup_p40.sh\" or set PYTHON_BIN/ENV_DIR." >&2
  exit 1
fi
if [[ -d "$OUT" && -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Use a fresh OUTPUT_DIR; directory is not empty: $OUT" >&2
  exit 1
fi
source "$ROOT/java_env.sh"
configure_research_java
"$PYTHON" -c 'import torch, torchvision, transformers, py_vncorenlp; assert torch.cuda.is_available(), "CUDA required"; print(torch.ones(1, device="cuda") + 1)'
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c 'import sys; from phobert_common.local_assets import validate_model_folder; validate_model_folder(sys.argv[1], "text"); validate_model_folder(sys.argv[2], "vncorenlp")' "$MODEL" "$VNC"
"$PYTHON" "$ROOT/check_data.py" --data-dir "${DATA_DIR:-$ROOT}" --image-dir "${IMAGE_DIR:-$ROOT/image/image}" --verify-images
ARGS=(
  --text_encoder phobert --pretrained_model "$MODEL" --vncorenlp_dir "$VNC"
  --noise_normalization "$NOISE_MODE"
  --text_cache_dir "${TEXT_CACHE_DIR:-$ROOT/cache/phobert_resnet_text}"
  --data_dir "${DATA_DIR:-$ROOT}" --image_dir "${IMAGE_DIR:-$ROOT/image/image}"
  --output_dir "$OUT" --num_imgs 7 --num_rois 4 --max_seq_length 170
  --train_batch_size "${TRAIN_BATCH_SIZE:-8}" --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}" --eval_batch_size "${EVAL_BATCH_SIZE:-1}"
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-8}" --learning_rate 3e-5 --warmup_proportion 0.1
  --seed "$SEED" --fusion_mode "$FUSION_MODE" --modality_dropout_prob "$MODALITY_DROPOUT_PROB"
  --do_train --do_eval
)
if [[ "${SURFACE_FEATURES:-0}" == "1" ]]; then
  ARGS+=(--surface_features)
fi
if [[ "${NOISE_AUGMENTATION:-0}" == "1" ]]; then
  ARGS+=(--noise_augmentation --noise_probability "${NOISE_PROBABILITY:-0.3}" --noise_severity "${NOISE_SEVERITY:-0.15}")
fi
if [[ "$CONSISTENCY_WEIGHT" != "0" ]]; then
  ARGS+=(--consistency_weight "$CONSISTENCY_WEIGHT")
fi
"$PYTHON" "$ROOT/run_multimodal_fcmf.py" \
  "${ARGS[@]}" "${PRECISION_ARGS[@]}"
