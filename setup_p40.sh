#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT/.venv}"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "This setup requires Linux x86_64 with an NVIDIA Tesla P40." >&2
  exit 1
fi
for requirements in requirements.txt requirements-p40.txt requirements-phobert-resnet.txt; do
  if [[ ! -r "$ROOT/$requirements" ]]; then
    echo "Missing or unreadable requirements: $ROOT/$requirements" >&2
    exit 1
  fi
done
source "$ROOT/java_env.sh"
configure_research_java
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable. Install/enable the NVIDIA driver before setup." >&2
  exit 1
fi
if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
  echo "Cannot access NVIDIA GPUs. Check the driver and GPU/container permissions." >&2
  exit 1
fi

if [[ -e "$ENV_DIR" || -L "$ENV_DIR" ]]; then
  if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "Existing environment is incomplete or not executable: $ENV_DIR" >&2
    echo 'Choose a fresh writable path, for example:' >&2
    echo 'export ENV_DIR="$HOME/.venvs/ztx2-p40-$(date +%Y%m%d-%H%M%S)"' >&2
    echo 'bash setup_p40.sh' >&2
    exit 1
  fi
elif command -v python3.10 >/dev/null 2>&1; then
  python3.10 -m venv --copies "$ENV_DIR"
elif command -v python3.11 >/dev/null 2>&1; then
  python3.11 -m venv --copies "$ENV_DIR"
elif command -v conda >/dev/null 2>&1; then
  conda create --yes --prefix "$ENV_DIR" python=3.10 pip
else
  echo "Python 3.10/3.11 was not found, and Conda is unavailable." >&2
  echo "Install Python 3.10/3.11 or make the conda command available, then rerun this script." >&2
  exit 1
fi

ENV_PYTHON="$ENV_DIR/bin/python"
if ! "$ENV_PYTHON" -c 'import sys; print("Environment Python:", sys.executable)'; then
  echo "Cannot execute environment Python: $ENV_PYTHON" >&2
  echo 'Check file/directory permissions and whether the filesystem is mounted noexec.' >&2
  echo "Diagnostic: ls -ld \"$ENV_DIR\" \"$ENV_DIR/bin\" \"$ENV_PYTHON\"" >&2
  echo "Diagnostic: findmnt -T \"$ENV_DIR\"" >&2
  exit 1
fi
"$ENV_PYTHON" - <<'PY'
import sys
if sys.version_info[:2] not in ((3, 10), (3, 11)):
    raise SystemExit('Environment must use Python 3.10 or 3.11; choose a fresh ENV_DIR.')
PY

# Keep mirror settings local to these pip subprocesses. HTTP(S)_PROXY and
# their lowercase equivalents remain inherited from the calling terminal.
pip_mirror() (
  unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_NO_INDEX PIP_FIND_LINKS
  export PIP_CONFIG_FILE=/dev/null
  "$ENV_PYTHON" -m pip --timeout 120 --retries 3 \
    --disable-pip-version-check "$@"
)

PYPI_MIRROR="${PYPI_MIRROR:-https://mirrors.aliyun.com/pypi/simple/}"
PYTORCH_MIRROR="${PYTORCH_MIRROR:-https://mirror.sjtu.edu.cn/pytorch-wheels/cu118/}"
PYTORCH_OFFICIAL="https://download.pytorch.org/whl/cu118"

pip_mirror install --index-url "$PYPI_MIRROR" --upgrade pip

# Read the CUDA pins from the requirements file, avoiding a second copy of
# the versions here. Metadata checks do not import a partially installed torch.
MISSING_TORCH_REQUIREMENTS="$("$ENV_PYTHON" - "$ROOT/requirements-p40.txt" <<'PY'
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

pins = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    match = re.fullmatch(r'(torch|torchvision)==([^\s#]+)', line.strip())
    if match:
        pins[match[1]] = match[2]
if set(pins) != {'torch', 'torchvision'} or any('+cu118' not in v for v in pins.values()):
    raise SystemExit('requirements-p40.txt must pin torch and torchvision CUDA 11.8 wheels.')
for name, pinned in pins.items():
    try:
        installed = version(name)
    except PackageNotFoundError:
        installed = None
    if installed != pinned:
        print(f'{name}=={pinned}')
PY
)"

TORCH_FIND_LINKS=()
if [[ -n "$MISSING_TORCH_REQUIREMENTS" ]]; then
  mapfile -t TORCH_REQUIREMENTS <<< "$MISSING_TORCH_REQUIREMENTS"
  TORCH_WHEEL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ztx2-p40-wheels.XXXXXXXX")"
  # Only remove files inside this script's private mktemp directory; preserve
  # the original exit status even when cleanup fails.
  cleanup_wheels() {
    local setup_status=$?
    trap - EXIT
    find "$TORCH_WHEEL_DIR" -maxdepth 1 -type f -delete || true
    rmdir -- "$TORCH_WHEEL_DIR" || true
    exit "$setup_status"
  }
  trap cleanup_wheels EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  TORCH_FIND_LINKS=(--find-links "$TORCH_WHEEL_DIR")
  echo "Downloading pinned CUDA 11.8 wheels from the PyTorch mirror..."
  if ! pip_mirror download --no-deps --only-binary=:all: \
    --index-url "$PYTORCH_MIRROR" --dest "$TORCH_WHEEL_DIR" \
    "${TORCH_REQUIREMENTS[@]}"; then
    if [[ "${PYTORCH_MIRROR%/}" == "${PYTORCH_OFFICIAL%/}" ]]; then
      echo "Could not download CUDA wheels. Check network access and terminal proxy settings." >&2
      exit 1
    fi
    echo "PyTorch mirror download failed; trying the official CUDA 11.8 index once." >&2
    if ! pip_mirror download --no-deps --only-binary=:all: \
      --index-url "$PYTORCH_OFFICIAL" --dest "$TORCH_WHEEL_DIR" \
      "${TORCH_REQUIREMENTS[@]}"; then
      echo "Could not download CUDA wheels from either source. Check network/proxy access." >&2
      exit 1
    fi
  fi
else
  echo "Pinned torch and torchvision CUDA wheels are already installed; skipping download."
fi

# Resolve all dependencies together against PyPI, with CUDA wheels supplied
# locally. Ordinary packages are never looked up on the PyTorch index.
pip_mirror install \
  --index-url "$PYPI_MIRROR" \
  "${TORCH_FIND_LINKS[@]}" \
  -r "$ROOT/requirements-p40.txt"
pip_mirror check
"$ENV_PYTHON" - "$ROOT" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import torch
import torchvision
import transformers
import underthesea
import ultralytics
import numpy
import cv2
import pandas
import PIL
import sklearn
import matplotlib
import sentencepiece
import tqdm
import loguru
import fcmf_framework.fcmf_modeling
import fcmf_framework.resnet_utils
import fcmf_framework.optimization
import vimacsa_dataset
import text_preprocess
import results_reporting
import training_steps
import py_vncorenlp
import jnius
import run_text_only
import run_TCVA
import research_inference
print("Dependency imports: OK")
print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch wheel.")
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
properties = torch.cuda.get_device_properties(0)
print(f"Total VRAM: {properties.total_memory / 1024**3:.2f} GiB")
# Execute a real CUDA kernel to catch unsupported wheels/driver problems.
x = torch.ones((32, 32), device='cuda')
if not torch.allclose(x @ x, torch.full_like(x, 32)):
    raise SystemExit("CUDA matrix multiplication failed.")
conv = torch.nn.Conv2d(3, 8, kernel_size=3).cuda()
features = torch.randn(2, 3, 16, 16, device='cuda', requires_grad=True)
conv(features).square().mean().backward()
if not all(t.grad is not None and torch.isfinite(t.grad).all().item()
           for t in (features, conv.weight, conv.bias)):
    raise SystemExit("CUDA convolution/backward failed.")
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device='cuda')
scores = torch.tensor([0.9, 0.8], device='cuda')
if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
    raise SystemExit("torchvision CUDA NMS failed.")
torch.cuda.synchronize()
print("CUDA matrix multiplication, convolution/backward and NMS: OK")
if "P40" not in torch.cuda.get_device_name(0).upper():
    print("Warning: detected GPU is not identified as a Tesla P40")
PY

# --help exits at argument parsing, before datasets/models are loaded.
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  "$ENV_PYTHON" "$ROOT/run_multimodal_fcmf.py" --help

echo
echo "Use the same environment for training:"
printf 'export ENV_DIR=%q\n' "$ENV_DIR"
if [[ -f "$ENV_DIR/conda-meta/history" ]]; then
  printf 'Environment ready. Activate it with: conda activate %q\n' "$ENV_DIR"
else
  printf 'Environment ready. Activate it with: source %q\n' "$ENV_DIR/bin/activate"
fi
echo "Start training with a small FP32 microbatch:"
printf 'ENV_DIR=%q TRAIN_BATCH_SIZE=8 EVAL_BATCH_SIZE=1 GRAD_ACCUM_STEPS=8 PRECISION=fp32 bash %q\n' \
  "$ENV_DIR" "$ROOT/train_seed0_p40.sh"
echo "Train both research contents after supplying PhoBERT/VnCoreNLP/images/ROI/ResNet weights:"
printf 'ENV_DIR=%q bash %q\n' "$ENV_DIR" "$ROOT/train_research_p40.sh"
