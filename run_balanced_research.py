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
from run_vnscl_c0_c4 import ROOT, SEEDS
from vnscl_metrics import locked_c4, read, read_selection, save


def tcva_command(args, seed):
    root = args.output_root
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
        str(root / "TCVA_full" / f"seed-{seed}"),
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


def write_metrics(output, models, label):
    rows = []
    for model, records in models.items():
        if set(records) != set(SEEDS):
            raise ValueError(f"Missing seeds for {model}")
        grouped = {}
        for seed in SEEDS:
            for aspect, sentiment, scores in metric_rows(records[seed]):
                grouped.setdefault((aspect, sentiment), []).append(scores)
        for (aspect, sentiment), scores in grouped.items():
            row = dict(model=model, label_field=label, aspect=aspect, sentiment=sentiment)
            for key, values in zip(("precision", "recall", "f1"), zip(*scores)):
                row.update({f"{key}_seed_{s}": v for s, v in zip(SEEDS, values)})
                row[key + "_mean"] = mean(values)
                row[key + "_std"] = stdev(values)
            rows.append(row)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def text_results(root, test_hash, lock):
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
        models[name] = records
    write_metrics(root / "clean_metrics.csv", models, "text_label")


def tcva_result(root, seed, test_hash):
    run = root / "TCVA_full" / f"seed-{seed}"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data_dir", "image_dir", "model", "vncorenlp", "output_root"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--stage", choices=("all", "vnscl", "tcva", "summarize"), default="all")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if root.exists() and any(root.iterdir()) and not (root / "vnscl" / "experiment.json").is_file():
        parser.error("Use a new output directory or a previous balanced run")
    text = root / "vnscl"
    os.environ.setdefault("TORCH_HOME", str(ROOT / "pretrained" / "torch"))
    if args.stage in ("all", "vnscl"):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "run_vnscl_c0_c4.py"),
                "--data_dir",
                str(args.data_dir),
                "--model",
                str(args.model),
                "--vncorenlp",
                str(args.vncorenlp),
                "--output_root",
                str(text),
            ],
            check=True,
        )
    test_hash = file_hash(args.data_dir / "test.json")
    lock = read_selection(text / "locked.json")
    experiment = lock["experiment"]
    if experiment["metric"] != VERSION or experiment["data"] != {
        k: file_hash(args.data_dir / f"{k}.json") for k in ("train", "dev")
    }:
        raise ValueError("VN_SCL selection does not match current train/dev splits or metric")
    text_results(text, test_hash, lock)
    if args.stage == "vnscl":
        return
    if args.stage != "summarize":
        checks = preflight(
            args.data_dir, args.image_dir, args.model, args.vncorenlp, label_field="text_img_label"
        )
        save(root / "tcva_preflight.json", checks)
        if checks["errors"]:
            raise SystemExit(" | ".join(checks["errors"]))
    records = {}
    for seed in SEEDS:
        run = root / "TCVA_full" / f"seed-{seed}"
        if args.stage != "summarize" and not (run / "evaluation-full-none.json").exists():
            subprocess.run(tcva_command(args, seed), check=True)
        records[seed] = tcva_result(root, seed, test_hash)
    write_metrics(
        root / "TCVA_full" / "clean_metrics.csv", {"TCVA_full": records}, "text_img_label"
    )


if __name__ == "__main__":
    main()
