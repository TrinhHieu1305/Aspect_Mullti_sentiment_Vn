"""Run the content-2 matrix or aggregate real evaluation artifacts."""

import argparse
import csv
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys


def analyze(report_path, output):
    path = Path(report_path)
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = json.loads(path.with_name(path.stem + "-predictions.json").read_text(encoding="utf-8"))
    summary = {}
    errors = []
    for aspect in report["aspects"]:
        wrong = [r for r in rows if r["truth"][aspect] != r["predictions"][aspect]]
        gates = [r["gates"][aspect] for r in rows if aspect in r["gates"]]
        helped = [
            r
            for r in rows
            if aspect in r["text_predictions"]
            and r["text_predictions"][aspect] != r["truth"][aspect]
            and r["predictions"][aspect] == r["truth"][aspect]
        ]
        harmed = [
            r
            for r in rows
            if aspect in r["text_predictions"]
            and r["text_predictions"][aspect] == r["truth"][aspect]
            and r["predictions"][aspect] != r["truth"][aspect]
        ]
        summary[aspect] = dict(
            count=len(rows),
            errors=len(wrong),
            helped=len(helped),
            harmed=len(harmed),
            mean_gates=[statistics.mean(g[i] for g in gates) for i in range(2)] if gates else None,
        )
        errors.extend(dict(aspect=aspect, **r) for r in wrong)
    Path(output).write_text(
        json.dumps(dict(report=str(path), summary=summary, errors=errors), indent=2),
        encoding="utf-8",
    )


def aggregate(paths, output):
    groups = {}
    clean = {}
    for path in paths:
        r = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = json.loads(Path(path).with_name("run_config.json").read_text(encoding="utf-8"))
        from phobert_common.config import digest

        signature = digest(
            {
                k: v
                for k, v in cfg.items()
                if k
                not in (
                    "seed",
                    "text_checkpoint",
                    "output_dir",
                    "data_dir",
                    "image_dir",
                    "text_cache_dir",
                    "evaluate_only",
                    "support",
                    "stress",
                    "test_file",
                )
            }
        )
        key = (
            r["variant"],
            r["label_field"],
            r["support"],
            r["stress"],
            r["source_sha256"],
            signature,
        )
        entries = groups.setdefault(key, {})
        if cfg["seed"] in entries:
            raise ValueError("Duplicate seed in same experimental condition")
        entries[cfg["seed"]] = r
        if (
            r["support"] == "full"
            and r["stress"] == "none"
            and r["source_sha256"] == r.get("clean_source_sha256")
        ):
            clean[(r["variant"], r["label_field"], signature, cfg["seed"])] = r["f_score"]
    rows = []
    for key, entries in groups.items():
        values = [r["f_score"] for r in entries.values()]
        drops = [
            clean[(key[0], key[1], key[5], seed)] - r["f_score"]
            for seed, r in entries.items()
            if (key[0], key[1], key[5], seed) in clean
        ]
        rows.append(
            dict(
                mean_f1_drop=statistics.mean(drops) if len(drops) == len(entries) else None,
                variant=key[0],
                label_field=key[1],
                support=key[2],
                stress=key[3],
                source_sha256=key[4],
                signature=key[5],
                seeds=sorted(entries),
                mean_f1=statistics.mean(values),
                std_f1=statistics.stdev(values) if len(values) > 1 else None,
                mean_seconds=statistics.mean(r["seconds"] for r in entries.values()),
                peak_memory_mb=max(r["peak_memory_mb"] for r in entries.values()),
            )
        )
    Path(output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with Path(output).with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def plot(source, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(Path(source).read_text(encoding="utf-8"))
    figure, axis = plt.subplots(figsize=(max(8, len(rows) * 0.55), 5))
    labels = [
        f"{r['variant']} {r['support']} {r['stress']}\n{r['source_sha256'][:6]}" for r in rows
    ]
    axis.bar(range(len(rows)), [r["mean_f1"] for r in rows], yerr=[r["std_f1"] or 0 for r in rows])
    axis.set_xticks(range(len(rows)), labels, rotation=70)
    axis.set_ylabel("Macro-F1 (mean over aspects)")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    for name in (
        "data_dir",
        "image_dir",
        "pretrained_model",
        "vncorenlp_dir",
        "output_root",
        "text_checkpoint",
    ):
        run.add_argument("--" + name, required=True)
    run.add_argument("--variants", nargs="+", default=["F0", "F1", "F2", "F3", "F4", "F5"])
    run.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    run.add_argument("--epochs", type=int, default=8)
    run.add_argument(
        "--label_field", choices=["text_label", "text_img_label"], default="text_label"
    )
    run.add_argument("--noise_normalization", choices=["off", "rules_v3"], default="rules_v3")
    run.add_argument("--execute", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--report", required=True)
    a.add_argument("--output", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--reports", nargs="+", required=True)
    a.add_argument("--output", required=True)
    a = sub.add_parser("plot")
    a.add_argument("--summary", required=True)
    a.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "analyze":
        return analyze(args.report, args.output)
    if args.command == "aggregate":
        return aggregate(args.reports, args.output)
    if args.command == "plot":
        return plot(args.summary, args.output)
    if len(set(args.seeds)) != len(args.seeds) or set(args.variants) - set(
        ("F0", "F1", "F2", "F3", "F4", "F5")
    ):
        p.error("Invalid variants or duplicate seeds")
    for variant in args.variants:
        for seed in args.seeds:
            checkpoint = args.text_checkpoint.format(seed=seed)
            command = [sys.executable, str(Path(__file__).with_name("run_TCVA.py"))]
            for name in (
                "data_dir",
                "image_dir",
                "pretrained_model",
                "vncorenlp_dir",
                "label_field",
                "noise_normalization",
            ):
                command += ["--" + name, str(getattr(args, name))]
            output = Path(args.output_root) / variant / f"seed-{seed}"
            command += [
                "--variant",
                variant,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--output_dir",
                str(output),
            ]
            if variant != "F0":
                command += ["--text_checkpoint", checkpoint]
            print(shlex.join(command), flush=True)
            if args.execute:
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.with_suffix(".console.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
