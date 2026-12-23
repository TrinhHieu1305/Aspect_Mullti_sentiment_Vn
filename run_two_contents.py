"""Plan/execute content 2 from existing content-1 runs and summarize both.

Never retrain or overwrite content 1. Commands are printed until --execute.
"""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys
from run_full_research import execute_tasks, protect_existing_manifest, restore_tasks
from research_protocol import VERSION


def summarize_both(content1_root, output_root, seeds):
    from summarize_research import summarize

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    first = summarize(content1_root, root / "content1_summary.json", seeds)
    second = summarize(root, root / "content2_summary.json", seeds, make_plot=True)
    combined = dict(
        metric_protocol=VERSION,
        content1_root=str(Path(content1_root).resolve()),
        content2_root=str(root.resolve()),
        content1_status=first["status"],
        content2_status=second["status"],
        conditions=first["conditions"] + second["conditions"],
        note="Real artifacts only; source content-1 runs are not copied or modified.",
    )
    (root / "two_contents_summary.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    return combined


def validate_input_paths(args):
    source = Path(args.content1_root)
    manifest = source / "robustness_suite" / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing content1_root robustness manifest: {manifest}")
    if args.processed_data_dir:
        directory = Path(args.processed_data_dir)
        for name in ("manifest.json", "train.json", "dev.json", "test.json"):
            if not (directory / name).is_file():
                raise FileNotFoundError(
                    f"Missing {directory / name}. Run prepare_TCVA_data.py first."
                )


def plan(args):
    validate_input_paths(args)
    root = Path(args.output_root).resolve()
    code = Path(__file__).resolve().parent
    source = Path(args.content1_root).resolve()
    from phobert_common.config import file_hash

    suite = source / "robustness_suite"
    manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != file_hash(Path(args.data_dir) / "test.json"):
        raise ValueError("Frozen suite was built from a different test split")
    for case in manifest["cases"]:
        if file_hash(suite / case["file"]) != case["sha256"]:
            raise ValueError("Frozen robustness case was modified")
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not settings or any(not k.replace("_", "").isalnum() for k in settings):
        raise ValueError("Model names must be nonempty alphanumeric/underscore identifiers")
    allowed = {
        "--aspect_attention",
        "--disable_aspect",
        "--disable_adaptive_fusion",
        "--disable_reliability",
        "--disable_modality_dropout",
        "--disable_image",
        "--disable_roi",
    }
    for name, flags in settings.items():
        if (
            not isinstance(flags, list)
            or any(flag not in allowed for flag in flags)
            or len(flags) != len(set(flags))
        ):
            raise ValueError(f"Invalid ablation flags for {name}")
    if getattr(args, "models", None):
        unknown = set(args.models) - set(settings)
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}")
        settings = {name: settings[name] for name in args.models}
    losses = getattr(args, "losses", None)
    label = getattr(args, "label_field", "text_label")
    cross_label = getattr(args, "cross_label_transfer", False)
    gamma = getattr(args, "focal_gamma", 2.0)
    if cross_label and label != "text_img_label":
        raise ValueError("--cross_label_transfer requires --label_field text_img_label")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("--focal_gamma must be finite and nonnegative")
    if losses and len(losses) != len(set(losses)):
        raise ValueError("Duplicate --losses would overwrite the same run")
    tasks = []
    for (profile, flags), loss in product(settings.items(), losses or ("ce",)):
        name = f"{profile}_{loss}" if losses else profile
        for seed in args.seeds:
            run = root / "content2" / name / f"seed-{seed}"
            checkpoint = (
                source
                / "content1/C4_enhanced"
                / f"seed-{seed}"
                / f"seed_{seed}_text_only_model.pth"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            command = [
                sys.executable,
                str(code / "train_TCVA.py"),
                "--data_dir",
                str(Path(args.data_dir).resolve()),
                "--image_dir",
                str(Path(args.image_dir).resolve()),
                "--pretrained_model",
                str(Path(args.model).resolve()),
                "--vncorenlp_dir",
                str(Path(args.vncorenlp).resolve()),
                "--output_dir",
                str(run),
                "--text_checkpoint",
                str(checkpoint),
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--variant",
                "F5",
                "--require_source_protocol",
                *flags,
            ]
            if args.processed_data_dir:
                command += ["--processed_data_dir", str(Path(args.processed_data_dir).resolve())]
            if label != "text_label":
                command += ["--label_field", label]
            if cross_label:
                command.append("--cross_label_transfer")
            if losses:
                command += ["--sentiment_loss", loss, "--focal_gamma", str(gamma)]
            if getattr(args, "fp16", False):
                command.append("--fp16")
            tasks.append(
                dict(id=f"train-{name}-{seed}", stage="train", status="pending", command=command)
            )
            for support in ("no_image", "no_roi", "no_visual"):
                tasks.append(
                    dict(
                        id=f"eval-{name}-{seed}-{support}",
                        stage="evaluate",
                        status="pending",
                        command=[
                            sys.executable,
                            str(code / "run_TCVA.py"),
                            "--output_dir",
                            str(run),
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
                            str(code / "run_TCVA.py"),
                            "--output_dir",
                            str(run),
                            "--evaluate_only",
                            "--stress",
                            stress,
                        ],
                    )
                )
            for case in manifest["cases"]:
                if case["kind"] == "clean":
                    continue
                tasks.append(
                    dict(
                        id=f'noise-{name}-{seed}-{case["name"]}',
                        stage="evaluate",
                        status="pending",
                        command=[
                            sys.executable,
                            str(code / "run_TCVA.py"),
                            "--output_dir",
                            str(run),
                            "--evaluate_only",
                            "--test_file",
                            str(suite / case["file"]),
                        ],
                    )
                )
    return tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("content1_root", "output_root"):
        p.add_argument("--" + key, required=True)
    for key, default in [
        ("data_dir", "."),
        ("image_dir", "image/image"),
        ("model", "phobert-base-v2"),
        ("vncorenlp", "VnCoreNLP-master"),
    ]:
        p.add_argument("--" + key, default=default)
    p.add_argument("--config", default=str(Path(__file__).parent / "configs/content2_tcva.json"))
    p.add_argument("--processed_data_dir")
    p.add_argument("--label_field", choices=("text_label", "text_img_label"), default="text_label")
    p.add_argument("--cross_label_transfer", action="store_true")
    p.add_argument("--losses", nargs="+", choices=("ce", "weighted_ce", "focal"))
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--models", nargs="+", help="Subset of profiles in the config")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--stage", choices=["all", "train", "evaluate", "summarize"], default="all")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (
        a.epochs < 1
        or len(set(a.seeds)) != len(a.seeds)
        or any(not 0 <= s < 2**32 for s in a.seeds)
    ):
        p.error("Invalid epochs/seeds")
    if a.resume and not a.execute:
        p.error("--resume requires --execute")
    root = Path(a.output_root).resolve()
    if a.stage == "summarize":
        summarize_both(a.content1_root, root, a.seeds)
        print("Summary written; missing results remain missing.")
        return
    tasks = plan(a)
    root.mkdir(parents=True, exist_ok=True)
    if a.stage != "all":
        tasks = [t for t in tasks if t["stage"] == a.stage]
    path = root / (
        "pipeline_status.json" if a.stage == "all" else f"pipeline_status-{a.stage}.json"
    )
    status = dict(status="planned", metric_protocol=VERSION, output_root=str(root), tasks=tasks)
    if a.resume:
        status, tasks = restore_tasks(path, tasks, root)
    else:
        protect_existing_manifest(path)

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        tmp.replace(path)

    save()
    print(json.dumps(dict(tasks=len(tasks), manifest=str(path))))
    if not a.execute:
        return
    from research_preflight import preflight

    status["preflight"] = preflight(a.data_dir, a.image_dir, a.model, a.vncorenlp)
    if status["preflight"]["status"] != "ready":
        status["status"] = "blocked"
        save()
        print(json.dumps(status["preflight"], indent=2))
        raise SystemExit(2)
    if not execute_tasks(tasks, status, save):
        raise SystemExit(1)
    summarize_both(a.content1_root, root, a.seeds)


if __name__ == "__main__":
    main()
