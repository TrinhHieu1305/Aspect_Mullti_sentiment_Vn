"""End-to-end thesis matrix; real execution is gated by hardware/assets checks."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from research_protocol import VERSION, ASSUMPTIONS


def plan(args):
    root = Path(args.output_root).resolve()
    script = Path(__file__).parent.resolve()
    tasks = []
    runs = []
    common = [
        "--data_dir",
        str(Path(args.data_dir).resolve()),
        "--pretrained_model",
        str(Path(args.model).resolve()),
        "--vncorenlp_dir",
        str(Path(args.vncorenlp).resolve()),
        "--noise_normalization",
        "rules_v3",
        "--label_field",
        "text_label",
    ]
    settings = {
        "C0_basic": ["--noise_normalization", "off"],
        "C1_normalized": [],
        "C2_features": ["--linguistic_features"],
        "C3_paired_ce": [
            "--linguistic_features",
            "--consistency_learning",
            "--consistency_weight",
            "0",
        ],
        "C4_enhanced": [
            "--linguistic_features",
            "--consistency_learning",
            "--consistency_weight",
            "1",
        ],
    }
    for name, flags in settings.items():
        if name in ("C3_paired_ce", "C4_enhanced"):
            # Keep the original comparison reproducible. The tuning runner
            # selects the expanded augmentation policy on dev only.
            flags += [
                "--noise_probability",
                "0.5",
                "--noise_severity",
                "0.3",
                "--noise_kinds",
                "teencode",
                "--clean_ce_weight",
                "0.5",
                "--consistency_temperature",
                "1",
                "--pair_strategy",
                "normalized_surface",
            ]
        for seed in args.seeds:
            output = root / "content1" / name / f"seed-{seed}"
            command = [
                sys.executable,
                str(script / "run_text_only.py"),
                *common,
                "--output_dir",
                str(output),
                "--seed",
                str(seed),
                "--num_train_epochs",
                str(args.epochs),
                "--eval_batch_size",
                "1",
                "--train_batch_size",
                "8",
                "--gradient_accumulation_steps",
                "8",
                "--do_train",
                "--do_eval",
                *flags,
            ]
            tasks.append(
                dict(id=f"train-{name}-{seed}", stage="train", command=command, status="pending")
            )
            runs.append(dict(phase="content1", name=name, seed=seed, path=output))
    variants = [(name, []) for name in ("F0", "F1", "F2", "F3", "F4", "F5")]
    variants += [("F1_plain_control", ["--plain_text_control"])]
    variants += [
        ("F5_minus_aspect", ["--disable_aspect"]),
        ("F5_minus_reliability", ["--disable_reliability"]),
    ]
    # F4 already supplies the no-modality-dropout ablation; do not train a duplicate.
    if getattr(args, "content", "all") == "content1":
        variants = []
    for name, flags in variants:
        for seed in args.seeds:
            output = root / "content2" / name / f"seed-{seed}"
            variant = name[:2]
            command = [
                sys.executable,
                str(script / "run_TCVA.py"),
                *common,
                "--image_dir",
                str(Path(args.image_dir).resolve()),
                "--output_dir",
                str(output),
                "--variant",
                variant,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                *flags,
            ]
            if variant != "F0":
                source = (
                    root
                    / "content1"
                    / ("C1_normalized" if name == "F1_plain_control" else "C4_enhanced")
                    / f"seed-{seed}"
                    / f"seed_{seed}_text_only_model.pth"
                )
                command += ["--text_checkpoint", str(source)]
            tasks.append(
                dict(id=f"train-{name}-{seed}", stage="train", command=command, status="pending")
            )
            runs.append(dict(phase="content2", name=name, seed=seed, path=output))
    suite = root / "robustness_suite"
    tasks.append(
        dict(
            id="build-suite",
            stage="evaluate",
            status="pending",
            command=[
                sys.executable,
                str(script / "robustness_benchmark.py"),
                "build",
                "--source",
                str(Path(args.data_dir).resolve() / "test.json"),
                "--output",
                str(suite),
                "--seed",
                "1729",
            ],
        )
    )
    for run in runs:
        output = run["path"]
        name = run["name"]
        seed = run["seed"]
        if run["phase"] == "content2":
            supports = ["no_image", "no_roi", "no_visual"] if name[:2] not in ("F0", "F1") else []
            for support in supports:
                tasks.append(
                    dict(
                        id=f"eval-{name}-{seed}-{support}",
                        stage="evaluate",
                        status="pending",
                        command=[
                            sys.executable,
                            str(script / "run_TCVA.py"),
                            "--output_dir",
                            str(output),
                            "--evaluate_only",
                            "--support",
                            support,
                        ],
                    )
                )
            for stress in ("shuffled", "zero"):
                tasks.append(
                    dict(
                        id=f"eval-{name}-{seed}-{stress}",
                        stage="evaluate",
                        status="pending",
                        command=[
                            sys.executable,
                            str(script / "run_TCVA.py"),
                            "--output_dir",
                            str(output),
                            "--evaluate_only",
                            "--stress",
                            stress,
                        ],
                    )
                )
        for kind in ("diacritics", "typo", "teencode", "whitespace", "unicode"):
            for level in ("0.1", "0.3", "0.5"):
                source = suite / f"{kind}-{level}.json"
                if run["phase"] == "content1":
                    command = [
                        sys.executable,
                        str(script / "run_text_only.py"),
                        *common,
                        "--output_dir",
                        str(output),
                        "--seed",
                        str(seed),
                        "--do_eval",
                        "--eval_file",
                        str(source),
                    ]
                    if name == "C0_basic":
                        command += ["--noise_normalization", "off"]
                else:
                    command = [
                        sys.executable,
                        str(script / "run_TCVA.py"),
                        "--output_dir",
                        str(output),
                        "--evaluate_only",
                        "--test_file",
                        str(source),
                    ]
                tasks.append(
                    dict(
                        id=f"noise-{name}-{seed}-{kind}-{level}",
                        stage="evaluate",
                        command=command,
                        status="pending",
                    )
                )
    return tasks, runs


def stream_task(command, stream):
    """Merge child stdout/stderr and tee live output to terminal and task log."""
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=environment,
    ) as process:
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
            process.wait()
            raise
    return subprocess.CompletedProcess(command, code)


def execute_tasks(tasks, status, save, runner=None):
    for index, task in enumerate(tasks, 1):
        if task["status"] == "complete":
            continue
        retry = task.get("status") in ("running", "failed") or task.get("attempts", 0) > 0
        task["attempts"] = task.get("attempts", 0) + 1
        task["status"] = "running"
        save()
        log = Path(status["output_root"]) / "logs" / (task["id"] + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        task["log"] = str(log)
        save()
        print(f"\n[{index}/{len(tasks)}] {task['id']}\nLog: {log}", flush=True)
        with log.open("a" if retry else "w", encoding="utf-8") as stream:
            if retry:
                stream.write(f"\n--- Retrying task, attempt {task['attempts']} ---\n")
            result = (
                stream_task(task["command"], stream)
                if runner is None
                else runner(task["command"], stdout=stream, stderr=subprocess.STDOUT, check=False)
            )
        task["status"] = "complete" if result.returncode == 0 else "failed"
        task["exit_code"] = result.returncode
        task["log"] = str(log)
        save()
        print(f"{task['id']}: {task['status']} (exit {result.returncode})", flush=True)
        if result.returncode:
            status["status"] = "failed"
            save()
            return False
    status["status"] = "executed"
    save()
    return True


def restore_tasks(path, selected, root):
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("output_root") != str(root) or previous.get("metric_protocol") != VERSION:
        raise ValueError("Resume output root/protocol mismatch")
    old = previous["tasks"]
    if [(t["id"], t["command"]) for t in old] != [(t["id"], t["command"]) for t in selected]:
        raise ValueError(
            "Resume plan mismatch; use the original seeds, epochs, stage, paths and Python environment"
        )
    if any(
        t["status"] not in ("complete", "running", "failed", "pending", "blocked_preflight")
        for t in old
    ):
        raise ValueError("Unknown task status in resume manifest")
    # Preserve the original manifest before any mutation or preflight.
    backup = path.with_name(path.stem + f".resume-backup-{time.time_ns()}.json")
    backup.write_bytes(path.read_bytes())
    return previous, old


def protect_existing_manifest(path):
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(
            t["status"] not in ("pending", "blocked_preflight") for t in previous.get("tasks", [])
        ):
            raise FileExistsError(
                f"Refusing to reset existing progress: {path}. Use --resume with the original plan; if progress was already reset but training finished, use --stage evaluate to reuse checkpoints."
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data_dir", "model", "vncorenlp", "output_root"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--image_dir", default="image/image")
    p.add_argument(
        "--content",
        choices=["all", "content1"],
        default="all",
        help="Select text-only C0-C4 or the full matrix",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--stage", choices=["all", "train", "evaluate", "summarize"], default="all")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip complete tasks in the existing manifest; retry interrupted tasks, not optimizer epochs",
    )
    args = p.parse_args()
    if (
        args.epochs < 1
        or any(not 0 <= seed < 2**32 for seed in args.seeds)
        or len(set(args.seeds)) != len(args.seeds)
    ):
        p.error("Invalid epochs/duplicate seeds")
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks, runs = plan(args)
    selected = [t for t in tasks if args.stage == "all" or t["stage"] == args.stage]
    status = dict(
        status="planned",
        output_root=str(root),
        metric_protocol=VERSION,
        assumptions=ASSUMPTIONS,
        content=args.content,
        tasks=selected,
        expected_seeds=args.seeds,
        human_annotation="pending unless adjudicated review supplied externally",
    )
    path = root / (
        "pipeline_status.json" if args.stage == "all" else "pipeline_status-" + args.stage + ".json"
    )
    if args.resume:
        if not args.execute:
            p.error("--resume requires --execute")
        status, selected = restore_tasks(path, selected, root)
        status["status"] = "resuming"
    elif args.stage != "summarize":
        protect_existing_manifest(path)

    def save():
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    save()
    print(
        json.dumps(
            dict(
                training_tasks=sum(t["stage"] == "train" for t in selected),
                evaluation_tasks=sum(t["stage"] == "evaluate" for t in selected),
                manifest=str(path),
            )
        )
    )
    if args.execute and selected:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault(
            "TORCH_HOME", str(Path(__file__).parent.resolve() / "pretrained/torch")
        )
        from research_preflight import preflight

        status["preflight"] = preflight(
            args.data_dir,
            args.image_dir,
            args.model,
            args.vncorenlp,
            text_only=args.content == "content1",
        )
        if status["preflight"]["status"] != "ready":
            status["status"] = "blocked"
            for task in selected:
                if task["status"] != "complete":
                    task["status"] = "blocked_preflight"
            save()
            print(json.dumps(status["preflight"], ensure_ascii=False, indent=2))
            raise SystemExit(2)
        if not execute_tasks(selected, status, save):
            raise SystemExit(1)
    if args.execute or args.stage == "summarize":
        from summarize_research import summarize

        summary = summarize(root, root / "research_summary.json", args.seeds, make_plot=True)
        if status["status"] == "executed":
            from TCVA_experiments import analyze

            for run in runs:
                if run["phase"] == "content2":
                    for report in run["path"].glob("evaluation-*.json"):
                        if not report.name.endswith(("-predictions.json", "-analysis.json")):
                            analyze(report, report.with_name(report.stem + "-analysis.json"))
        status["summary_status"] = summary["status"]
        save()


if __name__ == "__main__":
    main()
