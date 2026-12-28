#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
python_bin="${PYTHON:-$root/.venv/bin/python}"
case "${1:-}" in
  select|train|evaluate|all)
    source "$root/java_env.sh"
    configure_research_java
    "$python_bin" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
    ;;
esac
exec "$python_bin" -u run_paper_study.py "$@" \
    --output_root "${OUTPUT_DIR:-$root/output/VN_SCL_TCVA_balanced}" \
    --data_dir "${DATA_DIR:-$root}" --image_dir "${IMAGE_DIR:-$root/image/image}" \
    --model "${PHOBERT_DIR:-$root/phobert-base-v2}" --xlmr "${XLMR_DIR:-$root/xlm-roberta-base}" \
    --vncorenlp "${VNCORENLP_DIR:-$root/VnCoreNLP-master}"
