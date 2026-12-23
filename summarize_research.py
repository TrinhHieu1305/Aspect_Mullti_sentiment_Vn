"""Aggregate real fixed-protocol artifacts; missing runs stay missing."""

import argparse
import csv
import json
from pathlib import Path
import statistics
from phobert_common.config import digest
from research_protocol import VERSION


def summarize(root, output, expected_seeds=(0, 1, 2), make_plot=False):
    root = Path(root)
    groups = {}
    ignored = []
    reports = list(root.glob("content1/*/seed-*/test_results.json")) + list(
        root.glob("content1/*/seed-*/test-noisy-*.json")
    )
    reports += list(root.glob("content2/*/seed-*/evaluation-*.json"))
    for path in reports:
        if path.name.endswith(("-predictions.json", "-analysis.json")):
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("metric_protocol") != VERSION:
            ignored.append(str(path))
            continue
        cfg = json.loads(path.with_name("run_config.json").read_text(encoding="utf-8"))
        experiment = path.parent.parent.name
        phase = path.parent.parent.parent.name
        signature = digest(
            {
                k: v
                for k, v in cfg.items()
                if k
                not in (
                    "seed",
                    "output_dir",
                    "text_checkpoint",
                    "data_dir",
                    "image_dir",
                    "text_cache_dir",
                    "eval_file",
                    "test_file",
                    "do_train",
                    "do_eval",
                    "evaluate_only",
                    "support",
                    "stress",
                )
            }
        )
        source = r["source_sha256"]
        support = r.get("support", "full")
        stress = r.get("stress", "none")
        key = (phase, experiment, cfg["label_field"], signature, source, support, stress)
        seed = cfg["seed"]
        entries = groups.setdefault(key, {})
        if seed in entries:
            raise ValueError("Duplicate report for same experiment/seed/condition")
        entries[seed] = r
    clean = {}
    for key, entries in groups.items():
        for seed, r in entries.items():
            if (
                key[5] == "full"
                and key[6] == "none"
                and r["source_sha256"] == r.get("clean_source_sha256")
            ):
                clean[(key[:4], seed)] = r["f_score"]
    rows = []

    def mean(values):
        return statistics.mean(values) if values else None

    for key, entries in groups.items():
        values = [r["f_score"] for r in entries.values()]
        drops = [
            clean[(key[:4], s)] - r["f_score"] for s, r in entries.items() if (key[:4], s) in clean
        ]
        row = dict(
            phase=key[0],
            experiment=key[1],
            label_field=key[2],
            signature=key[3],
            source_sha256=key[4],
            support=key[5],
            stress=key[6],
            metric_protocol=VERSION,
            seeds=sorted(entries),
            missing_seeds=sorted(set(expected_seeds) - set(entries)),
            mean_f1=mean(values),
            std_f1=statistics.stdev(values) if len(values) > 1 else None,
            mean_f1_drop=mean(drops) if len(drops) == len(entries) else None,
            mean_seconds=mean([r["seconds"] for r in entries.values() if "seconds" in r]),
            peak_memory_mb=max((r.get("peak_memory_mb", 0) for r in entries.values()), default=0),
            aspects={
                a: dict(
                    mean_f1=mean([r["aspects"][a][2] for r in entries.values()]),
                    std_f1=(
                        statistics.stdev([r["aspects"][a][2] for r in entries.values()])
                        if len(entries) > 1
                        else None
                    ),
                )
                for a in next(iter(entries.values()))["aspects"]
            },
        )
        rows.append(row)
    result = dict(
        status="no_experimental_results" if not rows else "artifacts_aggregated",
        metric_protocol=VERSION,
        expected_seeds=list(expected_seeds),
        conditions=rows,
        ignored_legacy_reports=ignored,
        note="Coverage of all planned conditions must be checked in pipeline_status.json; null is not zero.",
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "phase",
        "experiment",
        "label_field",
        "signature",
        "source_sha256",
        "support",
        "stress",
        "metric_protocol",
        "seeds",
        "missing_seeds",
        "mean_f1",
        "std_f1",
        "mean_f1_drop",
        "mean_seconds",
        "peak_memory_mb",
    ]
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if make_plot and rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        selected = [
            r
            for r in rows
            if r["support"] == "full" and r["stress"] == "none" and r["mean_f1_drop"] == 0
        ]
        if selected:
            figure, axis = plt.subplots(figsize=(max(8, len(selected) * 0.7), 5))
            axis.bar(
                range(len(selected)),
                [r["mean_f1"] for r in selected],
                yerr=[r["std_f1"] or 0 for r in selected],
            )
            axis.set_xticks(range(len(selected)), [r["experiment"] for r in selected], rotation=55)
            axis.set_ylabel("Fixed-four macro-F1 (mean over aspects)")
            figure.tight_layout()
            figure.savefig(output.with_suffix(".png"), dpi=180)
            plt.close(figure)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    summarize(a.root, a.output, a.seeds, a.plot)
