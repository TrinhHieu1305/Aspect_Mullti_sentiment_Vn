"""Check smoke evidence and select one common TCVA loss on dev before test comparison."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_sweep import AS, table
from scripts.sweep_control import read
from research_protocol import VERSION

MODELS = ("TCVA_full", "TCVA_text_only")
LOSSES = ("ce", "weighted_ce", "focal")


def best_dev(run, epochs):
    dev = [
        json.loads(line)
        for line in (run / "dev_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if (
        len(dev) != epochs
        or len({d["epoch"] for d in dev}) != epochs
        or any(
            d["metric_protocol"] != VERSION
            or d["split"] != "dev"
            or not 0 <= d["f_score"] <= 1
            for d in dev
        )
    ):
        raise ValueError(run)
    return max(dev, key=lambda d: (d["f_score"], d["epoch"]))


def select_loss(scores):
    return max(
        LOSSES,
        key=lambda loss: mean(
            scores[model, loss, seed]["f_score"]
            for model in MODELS
            for seed in range(3)
        ),
    )


def compare(root, smoke=False):
    scores, runs, dev_rows = {}, {}, []
    for model in MODELS:
        for loss in ("ce",) if smoke else LOSSES:
            for seed in range(1 if smoke else 3):
                name = model if smoke else model + "_" + loss
                run = root / "content2" / name / f"seed-{seed}"
                cfg = read(run / "run_config.json")
                transfer = read(run / "text_transfer.json")
                if (
                    cfg["label_field"] != "text_img_label"
                    or cfg["sentiment_loss"] != loss
                    or cfg["seed"] != seed
                    or transfer["source_label_field"] != "text_label"
                    or transfer["target_label_field"] != "text_img_label"
                    or transfer["classifier_transfer"] != "fresh_target_head"
                ):
                    raise ValueError(run)
                d = best_dev(run, 1 if smoke else 8)
                scores[model, loss, seed] = d
                runs[model, loss, seed] = run
                dev_rows.append(
                    dict(
                        model=model,
                        loss=loss,
                        seed=seed,
                        epoch=d["epoch"],
                        dev_f1=d["f_score"],
                        train_seconds=d["train_seconds"],
                        peak_train_mb=d["peak_train_memory_mb"],
                        source=transfer["sha256"],
                    )
                )
    chosen = "ce" if smoke else select_loss(scores)
    table(root / "dev_selection.csv", dev_rows)
    print("Common loss:", chosen)
    tests = [("full", "none")]
    if not smoke:
        tests += [(s, "none") for s in ("no_image", "no_roi", "no_visual")]
        tests += [("full", s) for s in ("shuffled", "zero")]
    rows = []
    for seed in range(1 if smoke else 3):
        references = {}
        for model in MODELS:
            run = runs[model, chosen, seed]
            identity = (
                read(run / "text_transfer.json")["sha256"],
                read(run / "data_audit.json"),
            )
            if model == MODELS[0]:
                paired = identity
            elif paired != identity:
                raise ValueError("Unpaired C4 source or dataset")
            for support, stress in tests:
                result = read(run / f"evaluation-{support}-{stress}.json")
                if (
                    result["epoch"] != scores[model, chosen, seed]["epoch"]
                    or result["metric_protocol"] != VERSION
                    or result["label_field"] != "text_img_label"
                    or result["checkpoint_selection"] != "best_dev"
                    or result["source_sha256"]
                    != identity[1]["splits"]["test"]["sha256"]
                    or (result["support"], result["stress"]) != (support, stress)
                ):
                    raise ValueError(run)
                for aspect in AS:
                    f = (
                        result["f_score"]
                        if aspect == "overall"
                        else result["aspects"][aspect][2]
                    )
                    references.setdefault(aspect, f)
                    rows.append(
                        dict(
                            seed=seed,
                            loss=chosen,
                            model=model,
                            support=support,
                            stress=stress,
                            aspect=aspect,
                            f1=f,
                            full_minus_current=references[aspect] - f,
                            test_seconds=result["seconds"],
                            peak_eval_mb=result["peak_memory_mb"],
                        )
                    )
    table(root / "paired_comparison.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    compare(args.root, args.smoke)
