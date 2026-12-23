"""Run regressions; CUDA FP16 is checked on GPU, CPU checks use FP32."""

import argparse
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda", action="store_true",
        help="Require a working GPU and CUDA FP16 matmul before running tests",
    )
    args = parser.parse_args()
    try:
        import torch
    except ImportError as exc:
        parser.exit(2, f"PyTorch unavailable in {sys.executable}: {exc}\n")
    if args.require_cuda and not torch.cuda.is_available():
        parser.exit(2, "CUDA unavailable; GPU verification was not performed.\n")
    if torch.cuda.is_available():
        try:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                probe = torch.ones(2, 2, device="cuda")
                product = probe @ probe
            torch.cuda.synchronize()
            if product.dtype != torch.float16 or product.sum().item() != 8:
                raise RuntimeError("Unexpected CUDA FP16 probe output")
        except (OSError, RuntimeError) as exc:
            parser.exit(2, f"CUDA FP16 probe failed: {exc}\n")
        print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}", flush=True)
        print("ROI coverage: CPU FP32 + CUDA FP32/FP16 (train autocast).", flush=True)
    else:
        print("ROI coverage: CPU FP32 only; CUDA FP16 has not been verified.", flush=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped:
        print(
            f"NOT VERIFIED: {len(result.skipped)} tests skipped. Install required dependencies.",
            file=sys.stderr,
        )
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
