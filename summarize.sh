#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/balanced_env.sh"
run_balanced_stage summarize "$@"
