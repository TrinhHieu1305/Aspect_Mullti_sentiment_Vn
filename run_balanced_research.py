"""Official VN_SCL text_label selection followed by TCVA_full text_img_label transfer."""

import argparse
import csv
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from baseline_data import ASPECTS, POLARITIES
from phobert_common.config import file_hash
from research_preflight import preflight
from research_protocol import VERSION
from run_vnscl_c0_c4 import ROOT, summarize
from vnscl_metrics import locked_c4, read, read_selection, save

# The balanced summary and paper comparisons still use the original three seeds.
SEEDS = (0, 1, 2)
TRAIN_SEEDS = (*SEEDS, 3)


def tcva_command(args, seed):
    root = args.output_root / f"seed-{seed}"
    return [
        sys.executable,
        str(ROOT / "run_TCVA.py"),
        "--data_dir",
        str(args.data_dir),
        "--image_dir",
        str(args.image_dir),
        "--pretrained_model",
        str(args.model),
        "--vncorenlp_dir",
        str(args.vncorenlp),
        "--c4_lock",
        str(root / "vnscl" / "locked.json"),
        "--output_dir",
        str(root / "TCVA_full"),
        "--text_cache_dir",
        str(root / "tcva_cache"),
        "--seed",
        str(seed),
        "--epochs",
        "8",
        "--variant",
        "F5",
        "--aspect_attention",
        "--cross_label_transfer",
        "--label_field",
        "text_img_label",
        "--sentiment_loss",
        "weighted_ce",
    ]


def metric_rows(record):
    """Macro across aspects for a class, across classes for an aspect."""
    yield "all", "all", (record["precision_score"], record["recall_score"], record["f_score"])
    details = record["class_details"]
    for aspect in ASPECTS:
        yield aspect, "all", record["aspects"][aspect]
    for name, index in POLARITIES.items():
        values = []
        for aspect in ASPECTS:
            row = details[aspect]
            scores = [row[k][index] for k in ("precision", "recall", "f1")]
            yield aspect, name, scores
            values.append(scores)
        yield "all", name, [mean(column) for column in zip(*values)]


def write_metrics(output, models, label, seeds=SEEDS):
    rows = []
    for model, records in models.items():
        if set(records) != set(seeds):
            raise ValueError(f"Missing seeds for {model}")
        grouped = {}
        for seed in seeds:
            for aspect, sentiment, scores in metric_rows(records[seed]):
                grouped.setdefault((aspect, sentiment), []).append(scores)
        for (aspect, sentiment), scores in grouped.items():
            row = dict(model=model, label_field=label, aspect=aspect, sentiment=sentiment)
            for key, values in zip(("precision", "recall", "f1"), zip(*scores)):
                row.update({f"{key}_seed_{s}": v for s, v in zip(seeds, values)})
                row[key + "_mean"] = mean(values)
                row[key + "_std"] = stdev(values) if len(values) > 1 else None
            rows.append(row)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    from results_reporting import log_message
    title = f"seed {seeds[0]}" if len(seeds) == 1 else "Mean ± Std (seeds 0, 1, 2)"
    lines = [f"{label} | {title}",
             f"{'Model':<14} {'Precision':<22} {'Recall':<22} F1-score"]
    for row in rows:
        if row["aspect"] == row["sentiment"] == "all":
            values = []
            for key in ("precision", "recall", "f1"):
                value = f"{row[key + '_mean']:.6f}"
                if len(seeds) > 1:
                    value += f" ± {row[key + '_std']:.6f}"
                values.append(f"{value:<19}")
            lines.append(f"{row['model']:<14} " + "   ".join(values))
    log_message(output.parent, "\n".join(lines))


def text_results(test_hash, lock):
    rows = []
    models = {}
    for name in ("C0", "C1", "C2", "C3", "C4"):
        records = {}
        for item in lock["models"][name]:
            seed = item["seed"]
            report = read(Path(item["run"]) / "test_suite.json")
            if (
                seed in records
                or report["label_field"] != "text_label"
                or report["metric_protocol"] != VERSION
                or report["split"] != "test"
                or report["source_sha256"] != test_hash
                or item["config"].get("sentiment_loss", "ce")
                != ("weighted_ce" if name in ("C3", "C4") else "ce")
            ):
                raise ValueError(f"Unexpected VN_SCL report or loss for {name}, seed {seed}")
            records[seed] = report["clean"]
            rows.append(dict(model=name, seed=seed, **report["summary"]))
        models[name] = records
    return models, rows


def tcva_result(root, seed, test_hash):
    run = root / "TCVA_full"
    cfg = read(run / "run_config.json")
    source = read(run / "text_transfer.json")
    report = read(run / "evaluation-full-none.json")
    checkpoint, item, _ = locked_c4(root / "vnscl" / "locked.json", seed)
    if (
        cfg["seed"] != seed
        or cfg["variant"] != "F5"
        or not cfg["aspect_attention"]
        or cfg["sentiment_loss"] != "weighted_ce"
        or not cfg["cross_label_transfer"]
        or cfg["label_field"] != "text_img_label"
        or cfg["epochs"] != 8
        or any(
            cfg.get(k)
            for k in (
                "disable_image",
                "disable_roi",
                "disable_aspect",
                "disable_adaptive_fusion",
                "disable_reliability",
                "disable_modality_dropout",
            )
        )
        or source["sha256"] != item["checkpoint"]
        or file_hash(checkpoint) != source["sha256"]
        or source["classifier_transfer"] != "fresh_target_head"
        or report["label_field"] != "text_img_label"
        or report["source_sha256"] != test_hash
        or report["metric_protocol"] != VERSION
        or report["split"] != "test"
        or report["support"] != "full"
        or report["stress"] != "none"
    ):
        raise ValueError(f"Unexpected TCVA_full result for seed {seed}")
    return report


def validate_selection(root, data, seed):
    path = root / "vnscl" / "locked.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run bash train_content1.sh {seed} first")
    lock = read_selection(path)
    experiment = lock["experiment"]
    if experiment.get("seed") != seed or any(
        [item["seed"] for item in runs] != [seed] for runs in lock["models"].values()
    ):
        raise ValueError(f"Expected only seed {seed} in {path}")
    if experiment["metric"] != VERSION or experiment["data"] != {
        k: file_hash(data / f"{k}.json") for k in ("train", "dev")
    }:
        raise ValueError("VN_SCL selection does not match current train/dev splits or metric")
    checkpoint, item, _ = locked_c4(path, seed)
    if not checkpoint.is_file() or file_hash(checkpoint) != item["checkpoint"]:
        raise ValueError(f"Missing or changed C4 checkpoint for seed {seed}: {checkpoint}")
    return lock


def aggregate(args):
    test_hash = file_hash(args.data_dir / "test.json")
    models, configs, records, rows = {}, {}, {}, []
    for seed in SEEDS:
        root = args.output_root / f"seed-{seed}"
        lock = validate_selection(root, args.data_dir, seed)
        selected, summaries = text_results(test_hash, lock)
        rows.extend(summaries)
        configs[str(seed)] = {name: runs[0]["config"] for name, runs in lock["models"].items()}
        for name, results in selected.items():
            models.setdefault(name, {}).update(results)
        records[seed] = tcva_result(root, seed, test_hash)

    output = args.output_root / "summary"
    for name in ("vnscl", "TCVA_full"):
        (output / name).mkdir(parents=True, exist_ok=True)
    save(output / "selected_configs.json", configs)
    summarize(output / "vnscl", rows, SEEDS)
    write_metrics(output / "vnscl" / "clean_metrics.csv", models, "text_label")
    write_metrics(output / "TCVA_full" / "clean_metrics.csv", {"TCVA_full": records}, "text_img_label")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data_dir", "image_dir", "model", "vncorenlp", "output_root"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--stage", choices=("all", "vnscl", "tcva", "summarize"), default="all")
    parser.add_argument("--seed", type=int, choices=TRAIN_SEEDS)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    if args.stage == "summarize":
        if args.seed is not None:
            parser.error("summarize reads seeds 0, 1 and 2, omit --seed")
        aggregate(args)
        return
    if args.seed is None:
        parser.error("--seed is required for training (0, 1, 2 or 3)")
    seed = args.seed
    root = args.output_root / f"seed-{seed}"
    text = root / "vnscl"
    os.environ.setdefault("TORCH_HOME", str(ROOT / "pretrained" / "torch"))
    if args.stage in ("all", "vnscl"):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "run_vnscl_c0_c4.py"),
                "--data_dir", str(args.data_dir),
                "--model", str(args.model),
                "--vncorenlp", str(args.vncorenlp),
                "--output_root", str(args.output_root),
                "--seed", str(seed),
            ],
            check=True,
        )
    lock = validate_selection(root, args.data_dir, seed)
    test_hash = file_hash(args.data_dir / "test.json")
    models, _ = text_results(test_hash, lock)
    write_metrics(text / "clean_metrics.csv", models, "text_label", (seed,))
    if args.stage == "vnscl":
        return
    run = root / "TCVA_full"
    if not (run / "evaluation-full-none.json").is_file():
        if run.is_dir() and any(run.iterdir()):
            raise FileExistsError(
                f"Incomplete TCVA_full run at {run}: missing evaluation-full-none.json. "
                "Preserve this directory under another name before retrying."
            )
        checks = preflight(
            args.data_dir, args.image_dir, args.model, args.vncorenlp, label_field="text_img_label"
        )
        save(root / "tcva_preflight.json", checks)
        if checks["errors"]:
            raise SystemExit(" | ".join(checks["errors"]))
        subprocess.run(tcva_command(args, seed), check=True)
    record = tcva_result(root, seed, test_hash)
    write_metrics(run / "clean_metrics.csv", {"TCVA_full": {seed: record}}, "text_img_label", (seed,))


if __name__ == "__main__":
    main()
