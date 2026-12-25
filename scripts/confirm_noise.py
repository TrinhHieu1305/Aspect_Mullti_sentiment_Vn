"""Dev-selected VN-SCL confirmation, matched ablations and loss controls."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

from run_VN_SCL_noise_sweep import LEVELS, ROOT, execute, plan, write_json
from scripts.report_sweep import ASPECTS, table, validate_predictions
from scripts.sweep_control import read, validate_suite

LABELS = ("None", "Negative", "Neutral", "Positive")
METRICS = ("train_loss", "eval_loss", "f_score")


def variant(args, name, selected):
    level = 0 if name in ("C0", "C1") else selected
    tasks = [t for t in plan(args) if t["level"] == level]
    for task in tasks:
        cmd = task["command"]
        if name == "C0":
            cmd[cmd.index("--noise_normalization") + 1] = "off"
        if task["stage"] == "train":
            if name in ("C0", "C1"):
                cmd.remove("--linguistic_features")
            elif name == "C3":
                cmd[cmd.index("--consistency_weight") + 1] = "0"
            elif name in ("weighted_ce", "focal"):
                cmd.extend(["--sentiment_loss", name])
            else:
                raise ValueError(name)
    return tasks


def history(run, epochs):
    rows = [
        json.loads(line)
        for line in (run / "dev_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if [r["epoch"] for r in rows] != list(range(epochs)) or any(
        r["split"] != "dev" or not all(math.isfinite(r[k]) for k in METRICS)
        for r in rows
    ):
        raise ValueError(f"Invalid dev history in {run}")
    return rows


def best(rows):
    return max(rows, key=lambda r: (r["f_score"], r["epoch"]))


def select(histories):
    scores = {
        name: mean(best(rows)["f_score"] for rows in runs.values())
        for name, runs in histories.items()
    }
    # Zero is the C2 control. C3/C4 require effective noisy pairs.
    selected = max(LEVELS[1:], key=lambda n: scores[str(n)])
    return dict(selected=selected, dev_mean=scores)


def moments(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def curves(out, histories):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, key, title in zip(
        axes, METRICS, ("Train loss", "Dev loss", "Dev Macro-F1")
    ):
        for name, runs in histories.items():
            points = [moments([r[key] for r in epoch]) for epoch in zip(*runs.values())]
            x = range(1, len(points) + 1)
            (line,) = ax.plot(x, [m for m, _ in points], "o-", label=name)
            if len(runs) > 1:
                ax.fill_between(
                    x,
                    [m - s for m, s in points],
                    [m + s for m, s in points],
                    color=line.get_color(),
                    alpha=0.12,
                )
        ax.set(title=title, xlabel="Epoch", xticks=list(x))
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)


def collect(groups, suite, histories):
    scores = {}
    classes = []
    for name, runs in groups.items():
        for seed, run in runs.items():
            epoch = best(histories[name][seed])["epoch"]
            for case in suite["cases"]:
                level = case["level"]
                sha = case["sha256"] if level else suite["source_sha256"]
                stem = "test-noisy-" + sha[:12] if level else "test"
                record = read(run / (stem + ".json" if level else "test_results.json"))
                if (
                    record["epoch"] != epoch
                    or record["source_sha256"] != sha
                    or record["checkpoint_selection"] != "best_dev"
                ):
                    raise ValueError(f"Wrong checkpoint or test set in {run}")
                validate_predictions(
                    run / (stem + "_predictions.jsonl"), record, suite["count"]
                )
                scores[name, seed, level, "overall"] = record["f_score"]
                matrices = [
                    record["class_details"][a]["confusion_matrix"] for a in ASPECTS
                ]
                pooled = [
                    [sum(m[i][j] for m in matrices) for j in range(4)] for i in range(4)
                ]
                for aspect, matrix in zip([*ASPECTS, "pooled"], [*matrices, pooled]):
                    if aspect != "pooled":
                        scores[name, seed, level, aspect] = record["aspects"][aspect][2]
                    for i, row in enumerate(matrix):
                        support = sum(row)
                        classes.append(
                            dict(
                                model=name,
                                seed=seed,
                                test=level,
                                aspect=aspect,
                                truth=LABELS[i],
                                support=support,
                                recall=row[i] / max(1, support),
                                f1=2
                                * row[i]
                                / max(1, support + sum(r[i] for r in matrix)),
                                **dict(zip(LABELS, row)),
                            )
                        )
    return scores, classes


def report(out, groups, suite, histories, selected):
    scores, classes = collect(groups, suite, histories)
    table(out / "confusion.csv", classes)
    buckets = defaultdict(list)
    for row in classes:
        buckets[row["model"], row["test"], row["aspect"], row["truth"]].append(row)
    details = []
    for (model, test, aspect, label), rows in buckets.items():
        entry = dict(model=model, test=test, aspect=aspect, label=label)
        for key in ("recall", "f1"):
            entry[key + "_mean"], entry[key + "_std"] = moments([r[key] for r in rows])
        details.append(entry)
    table(out / "classes.csv", details)
    summary, matrix, checks = [], [], []
    for name, runs in groups.items():
        line = dict(model=name)
        for aspect in ("overall", *ASPECTS):
            for test in (*LEVELS, "mean_noise"):
                levels = LEVELS[1:] if test == "mean_noise" else [test]

                def values(model):
                    return [
                        mean(scores[model, s, t, aspect] for t in levels) for s in runs
                    ]

                vals = values(name)
                drops = [scores[name, s, 0, aspect] - v for s, v in zip(runs, vals)]
                delta = [v - b for v, b in zip(vals, values("0"))]
                m, sd = moments(vals)
                d, ds = moments(drops)
                summary.append(
                    dict(
                        model=name,
                        aspect=aspect,
                        test=test,
                        f1_mean=m,
                        f1_std=sd,
                        drop_mean=d,
                        drop_std=ds,
                        delta_vs_C2=mean(delta),
                        improved_seeds=sum(x > 0 for x in delta),
                    )
                )
                if aspect == "overall" and test != "mean_noise":
                    line[str(test)] = f"{100*m:.3f}" + (
                        f" ± {100*sd:.3f}" if sd is not None else ""
                    )
        if name.isdigit():
            matrix.append(line)
    for seed in groups["0"]:

        def metrics(name):
            clean, *noisy = [scores[name, seed, t, "overall"] for t in LEVELS]
            return clean, mean(noisy), clean - noisy[-1]

        a, b, c = metrics(str(selected))
        x, y, z = metrics("0")
        checks.append(
            dict(seed=seed, clean_gain=a - x, noisy_gain=b - y, drop_reduction=z - c)
        )
    table(out / "comparison.csv", summary)
    table(out / "matrix.csv", matrix)
    table(out / "gains.csv", checks)
    curves(out, histories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("execute", "resume", "trial"):
        mode.add_argument("--" + flag, action="store_true")
    opts = parser.parse_args()
    trial = opts.trial
    root = ROOT / "output" / ("noise_trial_v2" if trial else "noise_official_v2")
    out = ROOT / "reports" / root.name
    seeds, epochs = ([0], 1) if trial else ([0, 1, 2], 8)
    data = Path(os.getenv("DATA_DIR", ROOT))
    if trial:
        suite = read(root / "suite/manifest.json")
    else:
        _, suite, _ = validate_suite(root, data)
    groups, histories = {}, {}

    def register(name, path, level):
        status = read(path / "noise_summary.json")
        if status["incomplete_tasks"] or read(path / "suite/manifest.json") != suite:
            raise ValueError(f"Incomplete or incompatible results in {path}")
        groups[name] = {s: path / f"noise-{level:03d}" / f"seed-{s}" for s in seeds}
        histories[name] = {s: history(run, epochs) for s, run in groups[name].items()}

    for level in LEVELS:
        register(str(level), root, level)
    choice = select(histories)
    selected = choice["selected"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "selection.json", choice)
    report(out, groups, suite, histories, selected)
    if trial:
        return
    for name in ("C0", "C1", "C3", "weighted_ce", "focal"):
        path = root / "controls" / name
        args = SimpleNamespace(
            output_root=path,
            data_dir=str(data),
            seeds=seeds,
            epochs=epochs,
            model=os.getenv("PHOBERT_DIR", str(ROOT / "phobert-base-v2")),
            vncorenlp=os.getenv("VNCORENLP_DIR", str(ROOT / "VnCoreNLP-master")),
            resume=opts.resume and (path / "pipeline_status.json").exists(),
        )
        tasks = variant(args, name, selected)
        execute(args, tasks)
        register(name, path, tasks[0]["level"])
        if name in ("C3", "focal"):
            report(out, groups, suite, histories, selected)


if __name__ == "__main__":
    main()
