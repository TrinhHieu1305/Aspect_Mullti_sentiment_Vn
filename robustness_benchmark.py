"""Build frozen paired stress sets, evaluate saved runs, and summarize seeds."""

import argparse
import json
from pathlib import Path

from phobert_common.config import digest, file_hash
from phobert_common.preprocessing.augmentation import KINDS, BenchmarkNoise as NoiseAugmenter
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, safe_text


def read_records(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON list of records")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "comment" not in record:
            raise ValueError(f"Invalid record at index {index}")
        safe_text(record["comment"])
    return records


def write_json(path, value):
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def build(source, output, severities=(0.1, 0.3, 0.5), seed=1729, label_field="text_img_label"):
    records = read_records(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    normalizer = VietnameseNormalizerV3()
    for kind in ("clean",) + KINDS:
        for severity in (0.0,) if kind == "clean" else severities:
            augmenter = None if kind == "clean" else NoiseAugmenter((kind,), 1.0, severity, seed)
            changed = remaining = 0
            noisy_records = []
            for index, record in enumerate(records):
                text = safe_text(record["comment"])
                noisy = augmenter(text, index) if augmenter else text
                changed += noisy != text
                remaining += normalizer(noisy) != normalizer(text)
                noisy_records.append({**record, "comment": noisy})
            name = f"{kind}-{severity:g}"
            target = output / f"{name}.json"
            write_json(target, noisy_records)
            cases.append(
                dict(
                    name=name,
                    kind=kind,
                    severity=severity,
                    file=target.name,
                    sha256=file_hash(target),
                    changed_count=changed,
                    changed_fraction=changed / len(records),
                    changed_after_v3=remaining,
                )
            )
    manifest = dict(
        version="robustness-v1",
        source_sha256=file_hash(source),
        seed=seed,
        count=len(records),
        target=label_field,
        normalization=normalizer.metadata,
        warning="Synthetic stress tests; label preservation requires human spot checks. Unicode noise changes normalization form and should be neutralized by NFC.",
        cases=cases,
    )
    write_json(output / "manifest.json", manifest)
    return manifest


def audit_train(source, output):
    """Observe frozen candidate rules on train; never fit from dev/test."""
    from scripts.audit_noise import audit

    result = audit(source, Path(output).with_suffix(""), "train")
    write_json(output, result)


def evaluate(
    run_dir,
    suite_dir,
    output,
    device="cuda",
    batch_size=1,
    modality="full",
    model_path=None,
    vncorenlp_dir=None,
):
    import time
    import numpy as np
    import torch
    from sklearn.metrics import precision_recall_fscore_support
    from torch.utils.data import DataLoader
    from phobert_resnet_runtime import load_run, dataset, features

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if Path(output).exists():
        raise FileExistsError(output)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu only for CPU checks")
    cfg, tokenizer, segmenter, models = load_run(
        run_dir, torch.device(device), model_path, vncorenlp_dir
    )
    model, image, roi = models
    manifest = json.loads((Path(suite_dir) / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = Path(run_dir) / f"seed_{cfg['seed']}_fcmf_model.pth"
    report = dict(
        run_dir=str(run_dir),
        seed=cfg["seed"],
        config=cfg,
        checkpoint_sha256=file_hash(checkpoint),
        suite_sha256=file_hash(Path(suite_dir) / "manifest.json"),
        modality=modality,
        metric="sklearn macro over observed union labels, then mean over aspects",
        cases=[],
    )
    for case in manifest["cases"]:
        path = Path(suite_dir) / case["file"]
        if file_hash(path) != case["sha256"]:
            raise ValueError(f"Suite modified: {path}")
        records = read_records(path)
        if len(records) != manifest["count"]:
            raise ValueError("Suite record count mismatch")
        if modality == "shuffled":
            if len(records) < 2:
                raise ValueError("Shuffled visual stress needs at least two records")
            original = records
            records = [
                {**record, "list_img": original[(i + 1) % len(original)]["list_img"]}
                for i, record in enumerate(original)
            ]
        preprocessing_start = time.perf_counter()
        loader = DataLoader(
            dataset(
                cfg["data_dir"],
                cfg["image_dir"],
                records,
                tokenizer,
                segmenter,
                cfg["num_imgs"],
                cfg["num_rois"],
                use_surface_features=cfg.get("surface_features", False),
            ),
            batch_size=batch_size,
        )
        preprocessing_seconds = time.perf_counter() - preprocessing_start
        truth, predictions, gate_rows = [], [], []
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for batch in loader:
                encoded = list(features(batch, image, roi, torch.device(device)))
                if modality in ("no_image", "no_visual"):
                    encoded[8] = torch.zeros_like(encoded[8])
                if modality in ("no_roi", "no_visual"):
                    encoded[9] = torch.zeros_like(encoded[9])
                images, regions, coords, ids, types, mask, added, labels, imask, rmask, *extras = (
                    encoded
                )
                per_aspect, batch_gates = [], []
                for aspect in range(len(cfg["list_aspect"])):
                    result = model(
                        ids[:, aspect],
                        images,
                        regions,
                        coords,
                        types[:, aspect],
                        mask[:, aspect],
                        added[:, aspect],
                        aspect_ids=torch.full(
                            (ids.size(0),), aspect, dtype=torch.long, device=ids.device
                        ),
                        image_mask=imask,
                        roi_mask=rmask,
                        return_diagnostics=cfg.get("fusion_mode") == "text_centric",
                        surface_features=extras[0] if extras else None,
                    )
                    if isinstance(result, tuple):
                        logits, diagnostics = result
                        batch_gates.append(diagnostics["gates"].cpu().numpy())
                    else:
                        logits = result
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("Nonfinite logits during benchmark")
                    per_aspect.append(logits.argmax(-1).cpu().numpy())
                predictions.extend(np.stack(per_aspect, axis=1).tolist())
                truth.extend(labels.cpu().tolist())
                if batch_gates:
                    gate_rows.extend(np.stack(batch_gates, axis=1).tolist())
        if device == "cuda":
            torch.cuda.synchronize()
        aspects = {}
        y, p = np.asarray(truth), np.asarray(predictions)
        for i, name in enumerate(cfg["list_aspect"]):
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[:, i], p[:, i], average="macro", zero_division=0
            )
            aspects[name] = dict(precision=float(precision), recall=float(recall), f1=float(f1))
        row = dict(
            **case,
            aspects=aspects,
            macro_f1=float(np.mean([a["f1"] for a in aspects.values()])),
            preprocessing_seconds=preprocessing_seconds,
            seconds=time.perf_counter() - start,
            peak_memory_mb=torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0,
            truth=truth,
            predictions=predictions,
        )
        if gate_rows:
            row["mean_gates_by_aspect"] = np.mean(gate_rows, axis=0).tolist()
        report["cases"].append(row)
        print(case["name"], row["macro_f1"], flush=True)
    clean = next(row["macro_f1"] for row in report["cases"] if row["kind"] == "clean")
    for row in report["cases"]:
        row["f1_drop"] = clean - row["macro_f1"]
    write_json(output, report)
    return report


def summarize(paths, output):
    import statistics

    groups = {}
    seen = set()
    for path in paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = report["config"]
        experiment = (
            cfg.get("text_encoder"),
            cfg.get("noise_normalization", "off"),
            cfg.get("noise_augmentation", False),
            cfg.get("fusion_mode", "baseline"),
        )
        training_signature = digest(
            {
                k: cfg.get(k)
                for k in (
                    "num_train_epochs",
                    "learning_rate",
                    "train_batch_size",
                    "gradient_accumulation_steps",
                    "warmup_proportion",
                    "num_imgs",
                    "num_rois",
                    "fp16",
                    "noise_kinds",
                    "noise_probability",
                    "noise_severity",
                    "list_aspect",
                )
            }
        )
        identity = (
            experiment,
            training_signature,
            report["suite_sha256"],
            report["modality"],
            report["seed"],
        )
        if identity in seen:
            raise ValueError("Duplicate experiment/seed reports")
        seen.add(identity)
        for case in report["cases"]:
            key = (
                experiment,
                report["suite_sha256"],
                report["modality"],
                case["name"],
                training_signature,
            )
            groups.setdefault(key, []).append((report["seed"], case["macro_f1"], case["f1_drop"]))
    rows = []
    for key, values in groups.items():
        scores, drops = [v[1] for v in values], [v[2] for v in values]
        rows.append(
            dict(
                experiment=key[0],
                suite_sha256=key[1],
                modality=key[2],
                case=key[3],
                training_signature=key[4],
                seeds=[v[0] for v in values],
                mean_f1=statistics.mean(scores),
                std_f1=statistics.stdev(scores) if len(scores) > 1 else None,
                mean_f1_drop=statistics.mean(drops),
            )
        )
    write_json(output, rows)
    import csv

    fields = [
        "experiment",
        "suite_sha256",
        "modality",
        "case",
        "training_signature",
        "seeds",
        "mean_f1",
        "std_f1",
        "mean_f1_drop",
    ]
    with Path(output).with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(source, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(Path(source).read_text(encoding="utf-8"))
    groups = {}
    for row in rows:
        groups.setdefault(
            (
                tuple(row["experiment"]),
                row["modality"],
                row["suite_sha256"],
                row["training_signature"],
            ),
            [],
        ).append(row)
    figure, axes = plt.subplots(figsize=(12, 6))
    cases = list(dict.fromkeys(row["case"] for row in rows))
    for (experiment, modality, suite, signature), values in groups.items():
        mapping = {row["case"]: row for row in values}
        positions = [i for i, case in enumerate(cases) if case in mapping]
        selected = [mapping[cases[i]] for i in positions]
        axes.errorbar(
            positions,
            [r["mean_f1"] for r in selected],
            yerr=[r["std_f1"] or 0 for r in selected],
            marker="o",
            label=f"{experiment}, {modality}, {suite[:6]}, {signature[:6]}",
        )
    axes.set_xticks(range(len(cases)), cases, rotation=70)
    axes.set_ylabel("Macro-F1 (mean across aspects)")
    axes.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit-train")
    audit.add_argument("--train", required=True, type=Path)
    audit.add_argument("--output", required=True, type=Path)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--source", required=True, type=Path)
    build_parser.add_argument("--output", required=True, type=Path)
    build_parser.add_argument("--severities", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    build_parser.add_argument("--seed", type=int, default=1729)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--run-dir", required=True)
    evaluator.add_argument("--suite-dir", required=True)
    evaluator.add_argument("--output", required=True)
    evaluator.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    evaluator.add_argument("--batch-size", type=int, default=1)
    evaluator.add_argument(
        "--modality",
        choices=["full", "no_image", "no_roi", "no_visual", "shuffled"],
        default="full",
    )
    evaluator.add_argument("--model-path")
    evaluator.add_argument("--vncorenlp-dir")
    summary = commands.add_parser("summarize")
    summary.add_argument("--reports", nargs="+", required=True)
    summary.add_argument("--output", required=True)
    plot = commands.add_parser("plot")
    plot.add_argument("--summary", required=True)
    plot.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "audit-train":
        audit_train(args.train, args.output)
    elif args.command == "build":
        build(args.source, args.output, args.severities, args.seed)
    elif args.command == "evaluate":
        evaluate(
            args.run_dir,
            args.suite_dir,
            args.output,
            args.device,
            args.batch_size,
            args.modality,
            args.model_path,
            args.vncorenlp_dir,
        )
    elif args.command == "summarize":
        summarize(args.reports, args.output)
    else:
        plot_summary(args.summary, args.output)


if __name__ == "__main__":
    main()
