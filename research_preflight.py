"""Read-only checks for the full pretrained GPU experiment, with JSON evidence."""

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from baseline_data import audit, read_split
from phobert_common.local_assets import validate_model_folder


def preflight(
    data_dir,
    image_dir,
    model,
    vncorenlp,
    require_cuda=True,
    text_only=False,
    dev_only=False,
    label_field="text_label",
):
    errors = []
    info = {}
    for name, kind in ((model, "text"), (vncorenlp, "vncorenlp")):
        try:
            validate_model_folder(name, kind)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    java = shutil.which("java")
    if not java and os.environ.get("JAVA_HOME"):
        candidate = (
            Path(os.environ["JAVA_HOME"]) / "bin" / ("java.exe" if os.name == "nt" else "java")
        )
        if candidate.is_file():
            java = str(candidate)
    if java:
        try:
            result = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=15)
            info["java"] = result.stderr.strip() or result.stdout.strip()
            if result.returncode:
                errors.append("Java executable failed")
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append("Java probe failed: " + str(exc))
    else:
        errors.append("Java unavailable; install runtime and set PATH/JAVA_HOME")
    modules = ("torch", "transformers", "py_vncorenlp", "jnius", "numpy", "sklearn")
    if not text_only:
        modules += ("torchvision",)
    for module in modules:
        if module == "jnius" and not java:
            # PyJNIus raises a generic Exception when JAVA_HOME is absent.
            # The missing Java runtime is already recorded above.
            continue
        try:
            importlib.import_module(module)
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"Cannot import Python module {module}: {exc}")
    try:
        import torch

        info.update(torch_version=torch.__version__, cuda_available=torch.cuda.is_available())
        if require_cuda and not torch.cuda.is_available():
            errors.append("CUDA unavailable in this Python environment")
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            info.update(gpu=properties.name, gpu_memory_gib=properties.total_memory / 1024**3)
            if require_cuda and properties.total_memory < 12 * 1024**3:
                errors.append(
                    "Full pretrained matrix requires a GPU with at least 12 GiB; P40 target has 24 GiB"
                )
            probe = torch.ones(2, 2, device="cuda")
            if (probe @ probe).sum().item() != 8:
                errors.append("CUDA kernel probe failed")
    except (ImportError, OSError, RuntimeError) as exc:
        errors.append(str(exc))
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        try:
            r = subprocess.run(
                [nvidia, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            info["driver_gpus"] = r.stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["driver_probe_error"] = str(exc)
    try:
        splits = ("train", "dev") if dev_only else ("train", "dev", "test")
        info["data_audit"] = audit(data_dir, label_field, splits)
        if not text_only:
            referenced = {
                str(Path(image_dir) / name)
                for split in ("train", "dev", "test")
                for row in read_split(Path(data_dir) / (split + ".json"))
                for name in row.get("list_img", [])
            }
            missing = [p for p in sorted(referenced) if not Path(p).is_file()]
            info["images"] = dict(
                referenced=len(referenced), missing=len(missing), examples=missing[:5]
            )
            if missing:
                errors.append(f"Missing {len(missing)} referenced images")
            if not (Path(data_dir) / "roi_data.csv").is_file():
                errors.append("Missing roi_data.csv")
    except (ValueError, OSError, KeyError) as exc:
        errors.append("Data audit failed: " + str(exc))
    torch_home = Path(os.environ.get("TORCH_HOME", str(Path.cwd() / "pretrained/torch")))
    if not text_only and not (torch_home / "hub/checkpoints/resnet152-f82ba261.pth").is_file():
        errors.append(
            "Missing local ResNet152 ImageNet V2 weights under TORCH_HOME/hub/checkpoints"
        )
    return dict(
        status="ready" if not errors else "blocked",
        errors=errors,
        environment=info,
        pending_human_work="Normalization review gold labels must be adjudicated; this check cannot create them",
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data_dir", "model", "vncorenlp", "output"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--image_dir", default="image/image")
    p.add_argument("--text_only", action="store_true")
    a = p.parse_args()
    report = preflight(a.data_dir, a.image_dir, a.model, a.vncorenlp, text_only=a.text_only)
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "ready" else 2)
