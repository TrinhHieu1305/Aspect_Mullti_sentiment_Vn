"""Check C2 compatibility and evaluate the frozen clean control on the C4 suite."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phobert_common.config import file_hash
from research_protocol import VERSION
from run_VN_SCL_noise_sweep import LEVELS

REFERENCE_LEVEL = next(level for level in LEVELS if level > 0)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_suite(sweep, data):
    state = read(sweep / "pipeline_status.json")
    suite = sweep / "suite/manifest.json"
    manifest = read(suite)
    hashes = {s: file_hash(data / (s + ".json")) for s in ("train", "dev", "test")}
    if (
        hashes != state["identity"]["data"]
        or file_hash(suite) != state["suite_sha256"]
        or manifest["source_sha256"] != hashes["test"]
        or manifest["target"] != "text_label"
        or tuple(c["level"] for c in manifest["cases"]) != LEVELS
    ):
        raise ValueError("Dataset or suite mismatch")
    for case in manifest["cases"]:
        if file_hash(suite.parent / case["file"]) != case["sha256"]:
            raise ValueError(case["file"])
    return state, manifest, hashes


def check_config(source, reference, seed):
    config = read(source / "run_config.json")
    ref = read(reference / "run_config.json")
    keys = (
        "seed",
        "noise_normalization",
        "label_field",
        "linguistic_features",
        "feature_groups",
        "train_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "learning_rate",
        "warmup_proportion",
        "metric_protocol",
        "optimization_protocol",
        "pretrained_model",
    )
    if (
        any(config[k] != ref[k] for k in keys)
        or config["seed"] != seed
        or config["metric_protocol"] != VERSION
        or config["label_field"] != "text_label"
        or config["consistency_learning"]
        or config["objective_version"] != "clean-ce-v1"
        or not ref["consistency_learning"]
        or not config["linguistic_features"]
        or read(source / "text_metadata.json") != read(reference / "text_metadata.json")
    ):
        raise ValueError(f"Incompatible C2 control: {source}")
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--official",
        type=Path,
        default=ROOT / "output/content1_official_20261203_100937",
    )
    p.add_argument("--sweep", type=Path, default=ROOT / "output/content1_noise_sweep")
    p.add_argument("--output", type=Path, default=ROOT / "output/content1_zero_control")
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--model", type=Path, default=ROOT / "phobert-base-v2")
    p.add_argument("--vncorenlp", type=Path, default=ROOT / "VnCoreNLP-master")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    import torch

    _, suite, hashes = validate_suite(a.sweep, a.data)
    a.output.mkdir(exist_ok=True, parents=True)
    jobs = []
    for seed in range(3):
        source = a.official / f"content1/C2_features/seed-{seed}"
        config = check_config(source, a.sweep / f"noise-{REFERENCE_LEVEL:03d}/seed-{seed}", seed)
        model = source / f"seed_{seed}_text_only_model.pth"
        ckpt = torch.load(model, map_location="meta", weights_only=True)
        if (
            ckpt["training_config"] != config
            or ckpt["metric_protocol"] != VERSION
            or ckpt["data_fingerprints"] != hashes
            or json.loads(json.dumps(ckpt["text_metadata"]))
            != read(source / "text_metadata.json")
            or ckpt["epoch"] != read(source / "test_results.json")["epoch"]
        ):
            raise ValueError(f"Wrong checkpoint: {model}")
        del ckpt
        jobs.append(
            dict(
                seed=seed,
                checkpoint=str(model),
                sha256=file_hash(model),
                data=hashes,
                suite=file_hash(a.sweep / "suite/manifest.json"),
            )
        )
    identity = a.output / "control.json"
    if identity.exists() and read(identity) != jobs:
        raise ValueError("Control changed, use a new output")
    identity.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"Verified three C2 checkpoints and {len(LEVELS)} test sets", flush=True)
    if not a.execute:
        return
    for job in jobs:
        seed = job["seed"]
        model = Path(job["checkpoint"])
        dest = a.output / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        copy = dest / model.name
        if not copy.exists():
            shutil.copyfile(model, copy)
        if file_hash(copy) != job["sha256"]:
            raise ValueError(copy)
        shutil.copytree(
            model.parent / "tokenizer", dest / "tokenizer", dirs_exist_ok=True
        )
        shutil.copyfile(
            model.parent / "text_metadata.json", dest / "text_metadata.json"
        )
        for case in suite["cases"]:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run_text_only.py"),
                    "--do_eval",
                    "--seed",
                    str(seed),
                    "--output_dir",
                    str(dest),
                    "--data_dir",
                    str(a.data),
                    "--pretrained_model",
                    str(a.model),
                    "--vncorenlp_dir",
                    str(a.vncorenlp),
                    "--noise_normalization",
                    "rules_v3",
                    "--text_cache_dir",
                    str(a.output / "cache"),
                    "--label_field",
                    "text_label",
                    "--eval_file",
                    str(a.sweep / "suite" / case["file"]),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
