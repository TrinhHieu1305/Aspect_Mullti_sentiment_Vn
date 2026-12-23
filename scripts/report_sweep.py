"""Reconcile the server manifest, raw predictions, CSV and clean C2 control."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics as stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sweep_control import ROOT, REFERENCE_LEVEL, read, validate_suite, check_config
from run_VN_SCL_noise_sweep import LEVELS
from phobert_common.config import ASPECTS, file_hash
from research_protocol import VERSION

AS = ["overall", *ASPECTS]


def table(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fields or list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def validate_predictions(path, record, count):
    matrices = {a: [[0] * 4 for _ in range(4)] for a in ASPECTS}
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if row["sample_index"] != i:
                raise ValueError(path)
            for a in ASPECTS:
                y, pred = row["truth"][a], row["predictions"][a]
                if y not in range(4) or pred not in range(4):
                    raise ValueError(path)
                matrices[a][y][pred] += 1
    for a, m in matrices.items():
        if (
            sum(map(sum, m)) != count
            or m != record["class_details"][a]["confusion_matrix"]
        ):
            raise ValueError(f"Wrong prediction matrix: {path} {a}")
        f1 = stats.mean(
            2 * m[j][j] / max(1, sum(m[j]) + sum(r[j] for r in m)) for j in range(4)
        )
        if not math.isclose(f1, record["aspects"][a][2], abs_tol=1e-10):
            raise ValueError(f"Wrong F1: {path} {a}")
    if not math.isclose(
        stats.mean(record["aspects"][a][2] for a in ASPECTS), record["f_score"]
    ):
        raise ValueError(path)


def aggregate(values, level, aspect, tests):
    clean = [values[level, seed, "clean", aspect] for seed in range(3)]
    scores = [
        [values.get((level, seed, t, aspect)) for t in tests] for seed in range(3)
    ]
    row = dict(
        train_pct=level,
        aspect=aspect,
        test=tests[0] if len(tests) == 1 else "mean_noise",
        n=sum(None not in v for v in scores),
        f1_mean=None,
        f1_std=None,
        drop_mean=None,
        drop_std=None,
    )
    if row["n"] == 3:
        means = [stats.mean(v) for v in scores]
        drops = [x - y for x, y in zip(clean, means)]
        row.update(
            f1_mean=stats.mean(means),
            f1_std=stats.stdev(means),
            drop_mean=stats.mean(drops),
            drop_std=stats.stdev(drops),
        )
    return row


def report(a):
    state, suite, hashes = validate_suite(a.sweep, a.data)
    conditions = {"clean": hashes["test"]}
    conditions.update({f"noise-{c['level']:03d}": c["sha256"] for c in suite["cases"]})
    tasks = {(t["level"], t["seed"], t["condition"]): t for t in state["tasks"]}
    expected_tasks = {
        (level, seed, test) for level in LEVELS for seed in range(3) for test in conditions
    }
    if set(tasks) != expected_tasks or len(state["tasks"]) != len(expected_tasks):
        raise ValueError(f"Expected {len(expected_tasks)} unique tasks")
    # The optional archived C2 control must never replace the actual 0% sweep run.
    control_path = a.control / "control.json"
    jobs = read(control_path) if control_path.exists() else None
    levels = ("C2", *LEVELS) if jobs is not None else LEVELS
    values, evidence, errors, missing = {}, [], [], []
    controls = {}
    with (a.sweep / "noise_results.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (
                round(100 * float(r["train_severity"])),
                int(r["seed"]),
                r["test_condition"],
                r["aspect"],
            )
            score = float(r["macro_f1"])
            if k in values or not 0 <= score <= 1:
                raise ValueError(k)
            values[k] = score
    if set(values) != {(*key, aspect) for key in expected_tasks for aspect in AS}:
        raise ValueError("Incomplete per-seed CSV")
    for level in levels:
        is_control = level == "C2"
        for seed in range(3):
            base = a.official / f"content1/C2_features/seed-{seed}"
            if is_control:
                check_config(base, a.sweep / f"noise-{REFERENCE_LEVEL:03d}/seed-{seed}", seed)
                job = jobs[seed]
                if (
                    job["seed"] != seed
                    or job["data"] != hashes
                    or job["suite"] != state["suite_sha256"]
                    or job["sha256"]
                    != file_hash(base / f"seed_{seed}_text_only_model.pth")
                ):
                    raise ValueError(base)
                controls[seed] = job["sha256"]
                if (a.control / f"seed-{seed}").exists() and file_hash(
                    a.control / f"seed-{seed}/seed_{seed}_text_only_model.pth"
                ) != controls[seed]:
                    raise ValueError("Control checkpoint mismatch")
            for test, sha in conditions.items():
                clean = test == "clean"
                run = (
                    a.sweep / f"noise-{level:03d}/seed-{seed}"
                    if not is_control
                    else (base if clean else a.control / f"seed-{seed}")
                )
                path = run / (
                    "test_results.json" if clean else f"test-noisy-{sha[:12]}.json"
                )
                pred = run / (("test" if clean else path.stem) + "_predictions.jsonl")
                key = level, seed, test
                expected = {}
                if not is_control:
                    task = tasks[key]
                    if task["status"] != "complete" or task["stage"] != (
                        "train" if clean else "evaluate"
                    ):
                        raise ValueError(key)
                    expected = {Path(f).name: h for f, h in task["artifacts"].items()}
                    if path.name not in expected:
                        raise ValueError(key)
                    for name, h in expected.items():
                        item = run / name
                        if not item.is_file():
                            missing.append(str(item))
                        elif file_hash(item) != h:
                            raise ValueError(f"Hash mismatch: {item}")
                if not pred.exists() and not is_control:
                    missing.append(str(pred))
                status = "pending" if is_control else "csv_only"
                if path.exists():
                    record = read(path)
                    if (
                        record["source_sha256"] != sha
                        or record["clean_source_sha256"] != hashes["test"]
                        or record["metric_protocol"] != VERSION
                        or record["label_field"] != "text_label"
                        or record["checkpoint_selection"] != "best_dev"
                    ):
                        raise ValueError(path)
                    if is_control and not clean:
                        if (
                            seed not in controls
                            or record["epoch"]
                            != read(base / "test_results.json")["epoch"]
                        ):
                            raise ValueError(path)
                    status = "json"
                    if pred.exists():
                        validate_predictions(pred, record, suite["count"])
                        status = "predictions"
                    for aspect in AS:
                        val = (
                            record["f_score"]
                            if aspect == "overall"
                            else record["aspects"][aspect][2]
                        )
                        if not is_control and not math.isclose(
                            values[key + (aspect,)], val, abs_tol=1e-10
                        ):
                            raise ValueError((key, aspect))
                        values[key + (aspect,)] = val
                    for aspect in ASPECTS:
                        matrix = record["class_details"][aspect]["confusion_matrix"]
                        for i, row in enumerate(matrix):
                            for j, n in enumerate(row):
                                if i != j and n:
                                    errors.append(
                                        dict(
                                            train_pct=level,
                                            seed=seed,
                                            test=test,
                                            aspect=aspect,
                                            truth=i,
                                            predicted=j,
                                            count=n,
                                        )
                                    )
                elif not is_control:
                    for aspect in AS:
                        if key + (aspect,) not in values:
                            raise ValueError(key)
                evidence.append(
                    dict(
                        train_pct=level,
                        seed=seed,
                        test=test,
                        status=status,
                        f1=values.get(key + ("overall",)),
                        source_sha256=sha,
                        result=path.as_posix(),
                        sha256=expected.get(path.name)
                        or (file_hash(path) if path.exists() else ""),
                        prediction_sha256=file_hash(pred) if pred.exists() else "",
                    )
                )
    # Keep the unchanged 0% evaluation out of the noisy-test mean.
    noisy = [f"noise-{level:03d}" for level in LEVELS if level > 0]
    rows = [
        aggregate(values, l, b, ts)
        for l in levels
        for b in AS
        for ts in [[t] for t in conditions] + [noisy]
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    table(a.out / "sweep.csv", rows)
    table(a.out / "evidence.csv", evidence)
    table(a.out / "errors.csv", errors, ["train_pct", "seed", "test", "aspect", "truth", "predicted", "count"])
    summary = dict(
        train_with_clean=len(LEVELS) * 3,
        noisy_evaluations=len(LEVELS) * 3 * len(noisy),
        zero_evaluations=len(LEVELS) * 3,
        data=hashes,
        control_checkpoints=controls,
        manifest=file_hash(a.sweep / "pipeline_status.json"),
        suite=state["suite_sha256"],
        csv=file_hash(a.sweep / "noise_results.csv"),
        counts={
            k: sum(r["status"] == k for r in evidence)
            for k in ("predictions", "json", "csv_only", "pending")
        },
        missing=missing,
    )
    (a.out / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["counts"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for test, label, offset in [
        ("clean", "Test gốc", -0.09),
        ("mean_noise", f"Trung bình {len(noisy)} test nhiễu", 0.09),
    ]:
        series = [
            r
            for r in rows
            if r["aspect"] == "overall" and r["test"] == test and r["n"] == 3
        ]
        ax.errorbar(
            [levels.index(r["train_pct"]) + offset for r in series],
            [100 * r["f1_mean"] for r in series],
            yerr=[100 * r["f1_std"] for r in series],
            fmt="o",
            capsize=4,
            label=label,
        )
    ax.set_xticks(range(len(levels)), ["C2" if x == "C2" else f"{x}%" for x in levels])
    ax.set(
        ylabel="Macro-F1 (%)",
        xlabel="Tỷ lệ nhiễu khi huấn luyện",
        title="ViMACSA  |  Trung bình và độ lệch chuẩn giữa 3 seed",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out / "sweep.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name, path in dict(
        sweep="output/content1_noise_sweep",
        control="output/content1_zero_control",
        official="output/content1_official_20261203_100937",
        data=".",
        out="reports/audit_20261215",
    ).items():
        p.add_argument("--" + name, type=Path, default=ROOT / path)
    report(p.parse_args())
