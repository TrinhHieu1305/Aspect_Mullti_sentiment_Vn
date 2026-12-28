#!/usr/bin/env bash
# Shared launcher for single-seed runs and read-only model evaluation summaries.
run_balanced_stage() {
    local stage="$1" root
    shift
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    local -a flags=(--stage "$stage")
    if [[ "$stage" == summarize ]]; then
        if (( $# != 0 )); then echo "Usage: bash summarize.sh" >&2; return 2; fi
    else
        if [[ $# != 1 || ! "${1:-}" =~ ^[0123]$ ]]; then
            echo "Usage: bash $0 {0|1|2|3}" >&2
            return 2
        fi
        flags+=(--seed "$1")
        source "$root/java_env.sh"
        configure_research_java
    fi
    "${PYTHON:-python}" -u "$root/run_balanced_research.py" "${flags[@]}" \
        --data_dir "${DATA_DIR:-$root}" --image_dir "${IMAGE_DIR:-$root/image/image}" \
        --model "${PHOBERT_DIR:-$root/phobert-base-v2}" \
        --vncorenlp "${VNCORENLP_DIR:-$root/VnCoreNLP-master}" \
        --output_root "${OUTPUT_DIR:-$root/output/VN_SCL_TCVA_balanced}"
}
