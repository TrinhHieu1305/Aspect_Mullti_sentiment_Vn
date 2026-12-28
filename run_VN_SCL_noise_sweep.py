"""Compare clean VN_SCL training with four noise levels. Use --execute to train."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

from phobert_common.config import file_hash
from phobert_common.preprocessing.augmentation import KINDS, BenchmarkNoise
from robustness_benchmark import read_records

LEVELS = (0, 10, 30, 50, 100)
ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    """Write UTF-8 JSON via a sibling temporary file and atomic replacement."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_suite(source, output):
    """Freeze one test set per severity, including an unchanged 0% control."""
    records = read_records(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for level in LEVELS:
        augmenter = BenchmarkNoise(KINDS, 1.0, level / 100, 1729)
        rows = [{**r, "comment": augmenter(r["comment"], i)} for i, r in enumerate(records)]
        path = output / f"mixed-{level:03d}.json"
        write_json(path, rows)
        cases.append(
            dict(
                level=level,
                file=path.name,
                sha256=file_hash(path),
                changed_count=sum(a["comment"] != b["comment"] for a, b in zip(records, rows)),
            )
        )
    manifest = dict(
        version="content1-mixed-severity-v1",
        seed=1729,
        kinds=list(KINDS),
        probability=1.0,
        target="text_label",
        count=len(records),
        source_sha256=file_hash(source),
        cases=cases,
    )
    write_json(output / "manifest.json", manifest)
    return manifest


def plan(args):
    """Return sequential trainer commands; do not create files or load models."""
    root = Path(args.output_root).resolve()
    # The default adds no flag, so existing sweeps keep their exact commands.
    name = getattr(args, "normalization_profile", "full")
    profile = [] if name == "full" else ["--normalization_profile", name]
    common = [
        "--data_dir",
        str(Path(args.data_dir).resolve()),
        "--pretrained_model",
        str(Path(args.model).resolve()),
        "--vncorenlp_dir",
        str(Path(args.vncorenlp).resolve()),
        "--noise_normalization",
        "rules_v3",
        *profile,
        "--label_field",
        "text_label",
        "--text_cache_dir",
        str(root / "text_cache"),
    ]
    tasks = []
    for level in LEVELS:
        for seed in args.seeds:
            run = root / f"noise-{level:03d}" / f"seed-{seed}"
            base = [
                sys.executable,
                str(ROOT / "run_text_only.py"),
                *common,
                "--output_dir",
                str(run),
                "--seed",
                str(seed),
            ]
            task_id = f"train-{level:03d}-{seed}"
            # With no perturbation there are no pairs for consistency learning.
            paired = (
                [
                    "--consistency_learning",
                    "--consistency_weight",
                    "1",
                    "--consistency_temperature",
                    "1",
                    "--pair_strategy",
                    "normalized_surface",
                    "--empty_pair_policy",
                    "error",
                ]
                if level
                else []
            )
            tasks.append(
                dict(
                    id=task_id,
                    stage="train",
                    level=level,
                    seed=seed,
                    run=str(run),
                    condition="clean",
                    status="pending",
                    command=[
                        *base,
                        "--linguistic_features",
                        *paired,
                        "--noise_probability",
                        "1.0",
                        "--noise_severity",
                        str(level / 100),
                        "--noise_kinds",
                        *KINDS,
                        "--num_train_epochs",
                        str(args.epochs),
                        "--learning_rate",
                        "3e-5",
                        "--train_batch_size",
                        "8",
                        "--gradient_accumulation_steps",
                        "8",
                        "--eval_batch_size",
                        "1",
                        "--do_train",
                        "--do_eval",
                    ],
                )
            )
            for test_level in LEVELS:
                tasks.append(
                    dict(
                        id=f"eval-{level:03d}-{seed}-{test_level:03d}",
                        stage="evaluate",
                        level=level,
                        seed=seed,
                        run=str(run),
                        condition=f"noise-{test_level:03d}",
                        test_level=test_level,
                        status="pending",
                        command=[
                            *base,
                            "--do_eval",
                            "--eval_file",
                            str(root / "suite" / f"mixed-{test_level:03d}.json"),
                        ],
                    )
                )
    return tasks


def result_path(task, suite):
    """Resolve the result filename used by run_text_only.py for this task."""
    if task["stage"] == "train":
        return Path(task["run"]) / "test_results.json"
    case = next(c for c in suite["cases"] if c["level"] == task["test_level"])
    return Path(task["run"]) / ("test-noisy-" + case["sha256"][:12] + ".json")


def summarize(root, tasks, suite, seeds):
    """Validate completed artifacts and export per-seed and aggregate metrics."""
    rows, issues = [], []
    clean_scores = {}
    for task in tasks:
        if task["status"] != "complete":
            issues.append(dict(task=task["id"], status=task["status"], error=task.get("error")))
            continue
        try:
            for artifact, sha in task["artifacts"].items():
                if file_hash(artifact) != sha:
                    raise ValueError("Artifact changed: " + artifact)
        except (OSError, ValueError) as exc:
            issues.append(dict(task=task["id"], status="invalid_artifact", error=str(exc)))
            continue
        path = result_path(task, suite)
        record = json.loads(path.read_text(encoding="utf-8"))
        scores = {
            "overall": (record["precision_score"], record["recall_score"], record["f_score"]),
            **record["aspects"],
        }
        for aspect, (precision, recall, f1) in scores.items():
            key = (task["level"], task["seed"], aspect)
            if task["condition"] == "clean":
                clean_scores[key] = f1
            rows.append(
                dict(
                    train_severity=task["level"] / 100,
                    seed=task["seed"],
                    test_condition=task["condition"],
                    aspect=aspect,
                    precision=precision,
                    recall=recall,
                    macro_f1=f1,
                    f1_drop=None,
                )
            )
    # Resolve baselines after reading all tasks; persisted task order is not an invariant.
    for row in rows:
        key = (round(row["train_severity"] * 100), row["seed"], row["aspect"])
        if key in clean_scores:
            row["f1_drop"] = clean_scores[key] - row["macro_f1"]
    groups = {}
    for row in rows:
        key = (row["train_severity"], row["test_condition"], row["aspect"])
        groups.setdefault(key, []).append(row)
    aggregates = []
    for (level, condition, aspect), values in groups.items():
        entry = dict(
            train_severity=level,
            test_condition=condition,
            aspect=aspect,
            seed_count=len(values),
            missing_seeds=sorted(set(seeds) - {v["seed"] for v in values}),
        )
        for metric in ("precision", "recall", "macro_f1", "f1_drop"):
            scores = [v[metric] for v in values if v[metric] is not None]
            entry[metric + "_mean"] = statistics.mean(scores) if scores else None
            entry[metric + "_std"] = statistics.stdev(scores) if len(scores) > 1 else None
        aggregates.append(entry)
    report = dict(
        rows=rows,
        aggregates=aggregates,
        incomplete_tasks=issues,
        expected_runs=sum(t.get("stage") == "train" for t in tasks),
        expected_evaluations=len(tasks),
    )
    write_json(root / "noise_summary.json", report)
    for name, values in (("noise_results.csv", rows), ("noise_summary.csv", aggregates)):
        fields = (
            list(values[0])
            if values
            else (
                [
                    "train_severity",
                    "seed",
                    "test_condition",
                    "aspect",
                    "precision",
                    "recall",
                    "macro_f1",
                    "f1_drop",
                ]
                if name == "noise_results.csv"
                else ["train_severity", "test_condition", "aspect", "seed_count", "missing_seeds"]
                + [
                    metric + suffix
                    for metric in ("precision", "recall", "macro_f1", "f1_drop")
                    for suffix in ("_mean", "_std")
                ]
            )
        )
        with (root / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
    return report


def execute(args, tasks):
    """Preflight, freeze test data, run tasks sequentially and persist resumable state."""
    from research_preflight import preflight
    from run_full_research import stream_task

    root = Path(args.output_root).resolve()
    source_paths = sorted(
        set(ROOT.glob("*.py"))
        | set((ROOT / "phobert_common").rglob("*.py"))
        | set((ROOT / "fcmf_framework").rglob("*.py"))
    )
    identity = dict(
        version=2,
        tasks=[
            {k: v for k, v in t.items() if k not in ("status", "error", "artifacts")} for t in tasks
        ],
        data={s: file_hash(Path(args.data_dir) / f"{s}.json") for s in ("train", "dev", "test")},
        code={p.relative_to(ROOT).as_posix(): file_hash(p) for p in source_paths},
    )
    state_path = root / "pipeline_status.json"
    if args.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["identity"] != identity:
            raise ValueError(
                "Resume configuration/data/code mismatch; use the original configuration or a new output root"
            )
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Output must be empty; use --resume or a new output root")
        root.mkdir(parents=True, exist_ok=True)
        state = dict(identity=identity, tasks=tasks)
        write_json(state_path, state)
    report = preflight(args.data_dir, "", args.model, args.vncorenlp, text_only=True)
    write_json(root / "preflight.json", report)
    if report["status"] != "ready":
        summarize(root, state["tasks"], {}, args.seeds)
        raise RuntimeError("Preflight blocked: " + "; ".join(report["errors"]))
    suite_dir = root / "suite"
    if not (suite_dir / "manifest.json").exists():
        if suite_dir.exists():
            suite_dir.rename(root / f"suite-interrupted-{time.time_ns()}")
        build_suite(Path(args.data_dir) / "test.json", suite_dir)
    suite = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    suite_hash = file_hash(suite_dir / "manifest.json")
    if state.get("suite_sha256", suite_hash) != suite_hash:
        raise ValueError("Frozen suite manifest modified")
    state["suite_sha256"] = suite_hash
    write_json(state_path, state)
    if suite["source_sha256"] != identity["data"]["test"]:
        raise ValueError("Suite source mismatch")
    for case in suite["cases"]:
        if file_hash(suite_dir / case["file"]) != case["sha256"]:
            raise ValueError("Frozen test suite modified")
    (root / "logs").mkdir(exist_ok=True)
    tasks = state["tasks"]
    try:
        for task in tasks:
            path = result_path(task, suite)
            if task["status"] == "complete":
                for artifact, sha in task["artifacts"].items():
                    if file_hash(artifact) != sha:
                        raise ValueError("Completed artifact missing/modified: " + artifact)
                continue
            # An interrupted training cannot resume optimizer state. Preserve it and restart.
            run = Path(task["run"])
            if task["stage"] == "train" and run.exists():
                run.rename(run.with_name(run.name + f"-interrupted-{time.time_ns()}"))
            task.update(status="running", error=None)
            write_json(state_path, state)
            try:
                with (root / "logs" / (task["id"] + ".log")).open("a", encoding="utf-8") as stream:
                    result = stream_task(task["command"], stream)
                if result.returncode:
                    raise RuntimeError(f"Child exited with code {result.returncode}")
                artifacts = [path]
                if task["stage"] == "train":
                    artifacts += [
                        run / f"seed_{task['seed']}_text_only_model.pth",
                        run / "run_config.json",
                    ]
                task["artifacts"] = {str(p): file_hash(p) for p in artifacts}
                task["status"] = "complete"
            except BaseException as exc:
                task.update(status="failed", error=str(exc) or type(exc).__name__)
                raise
            finally:
                write_json(state_path, state)
    finally:
        summarize(root, tasks, suite, args.seeds)


def main():
    """Parse CLI options and select planning, execution or report regeneration."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("data_dir", "."),
        ("model", "phobert-base-v2"),
        ("vncorenlp", "VnCoreNLP-master"),
        ("output_root", "output/content1_noise_sweep"),
    ):
        parser.add_argument("--" + name, default=default)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument(
        "--normalization_profile",
        choices=["full", "conservative", "extended", "robust_v2", "robust_v3"],
        default="full",
        help="robust_v3 restores missing diacritics before PhoBERT",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--summarize", action="store_true", help="Rebuild reports without loading models"
    )
    args = parser.parse_args()
    if (
        args.epochs < 1
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= s < 2**32 for s in args.seeds)
    ):
        parser.error("Positive epochs and distinct seeds in [0, 2**32) required")
    if args.summarize:
        root = Path(args.output_root).resolve()
        state = json.loads((root / "pipeline_status.json").read_text(encoding="utf-8"))
        suite_path = root / "suite/manifest.json"
        suite = json.loads(suite_path.read_text(encoding="utf-8")) if suite_path.exists() else {}
        seeds = sorted({t["seed"] for t in state["tasks"]})
        summarize(root, state["tasks"], suite, seeds)
    elif args.execute:
        execute(args, plan(args))
    else:
        tasks = plan(args)
        print(
            json.dumps(
                dict(
                    tasks=tasks,
                    training_runs=sum(t["stage"] == "train" for t in tasks),
                    evaluations=len(tasks),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
