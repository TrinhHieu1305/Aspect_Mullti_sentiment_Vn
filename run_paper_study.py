"""Run the three-seed paper comparisons alongside an existing balanced study.

One loss is chosen for every TCVA model on mean dev F1 before those runs score test.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from baseline_data import ASPECTS
from phobert_common.config import digest, file_hash
from run_balanced_research import (
    SEEDS,
    ROOT,
    aggregate,
    validate_selection,
    tcva_result,
    text_results,
)
from run_vnscl_c0_c4 import Experiment
from scripts.tcva_compare import LOSSES, MODELS as LOSS_MODELS, best_dev, select_loss
from vnscl_metrics import read, read_selection, save
from paper_report import audit, report, require, validate_data, validate_eval

FCMF = {"PhoBERT_FCMF": "phobert", "XLMR_FCMF": "xlm-roberta"}
PROFILES = read(ROOT / "configs/TCVA.json")
CORE = ["TCVA_text_only", "TCVA_image_only_support", "TCVA_roi_only_support"]
VARIANTS = [f"F{i}" for i in range(5)]
EXTRA = [
    "TCVA_no_token_attention",
    "TCVA_no_aspect_embedding",
    "TCVA_fixed_fusion",
    "TCVA_no_reliability",
    "TCVA_no_dropout",
]
CANDIDATES = {f"{name}_{loss}": (name, loss) for name in LOSS_MODELS for loss in LOSSES}
# train_content2.sh already trained this candidate for every seed.
BALANCED = "TCVA_full_weighted_ce"
FIXED = "weighted_ce"
# Candidates of one seed may differ from its balanced run only in these settings.
# Data and C4 paths are compared by hash instead.
VARYING = {
    "output_dir",
    "text_cache_dir",
    "sentiment_loss",
    "disable_image",
    "disable_roi",
    "skip_test",
    "data_dir",
    "image_dir",
    "pretrained_model",
    "vncorenlp_dir",
    "text_checkpoint",
    "c4_lock",
}
CONTROLS = ["clean_weighted", "paired_ce"]
STRESS = [
    ("no_image", "none"),
    ("no_roi", "none"),
    ("no_visual", "none"),
    ("full", "shuffled"),
    ("full", "zero"),
]


def models(extended, loss=FIXED):
    others = [name for name, (_, kind) in CANDIDATES.items() if kind != loss]
    return [*FCMF, *CORE, *VARIANTS] + ([*EXTRA, *others] if extended else [])


def candidate(name, loss):
    """Loss candidate that provides a reported model, or None for other models."""
    if name in CANDIDATES:
        return name
    name = {"F5": "TCVA_full"}.get(name, name)
    return f"{name}_{loss}" if name in LOSS_MODELS else None


def balanced(a, seed):
    return a.output_root / f"seed-{seed}"


def command(a, name, seed, dest, loss=FIXED):
    common = [
        "--data_dir",
        a.data_dir,
        "--image_dir",
        a.image_dir,
        "--output_dir",
        dest,
        "--seed",
        seed,
        "--label_field",
        "text_img_label",
        "--vncorenlp_dir",
        a.vncorenlp,
        "--text_cache_dir",
        dest.parent / "cache",
        "--pretrained_model",
        a.xlmr if name == "XLMR_FCMF" else a.model,
    ]
    if name in FCMF:
        cmd = [
            sys.executable,
            ROOT / "run_multimodal_fcmf.py",
            *common,
            "--text_encoder",
            FCMF[name],
            "--fixed_four",
            "--list_aspect",
            *ASPECTS,
            "--num_polarity",
            4,
            "--num_imgs",
            7,
            "--num_rois",
            4,
            "--fusion_mode",
            "baseline",
            "--noise_normalization",
            "off",
            "--train_batch_size",
            8,
            "--eval_batch_size",
            1,
            "--gradient_accumulation_steps",
            8,
            "--num_train_epochs",
            8,
            "--learning_rate",
            "3e-5",
            "--warmup_proportion",
            0.1,
            "--do_train",
            "--do_eval",
        ]
    else:
        profile, loss = CANDIDATES.get(name, (name, loss))
        variant = profile if profile in VARIANTS else "F5"
        flags = PROFILES.get(profile, [] if variant in ("F0", "F1") else ["--aspect_attention"])
        cmd = [
            sys.executable,
            ROOT / "run_TCVA.py",
            *common,
            "--epochs",
            8,
            "--variant",
            variant,
            "--sentiment_loss",
            loss,
            *flags,
        ]
        if variant != "F0":
            cmd += ["--c4_lock", balanced(a, seed) / "vnscl/locked.json", "--cross_label_transfer"]
        if name in CANDIDATES:
            cmd.append("--skip_test")
    return list(map(str, cmd))


def controls(lock):
    c2, c3 = (lock["models"][name][0]["config"] for name in ("C2", "C3"))
    varying = {
        "consistency_learning",
        "guard_pairs",
        "noise_probability",
        "noise_severity",
        "noise_kinds",
        "clean_ce_weight",
        "sentiment_loss",
        "pair_strategy",
    }
    if (
        c2["consistency_learning"]
        or not c3["consistency_learning"]
        or c3["consistency_weight"]
        or c2["sentiment_loss"] != "ce"
        or c3["sentiment_loss"] != "weighted_ce"
        or any(c2.get(k) != c3.get(k) for k in (c2.keys() | c3.keys()) - varying)
    ):
        raise ValueError("C2 and C3 are not matched controls")
    return dict(
        clean_weighted=dict(c2, sentiment_loss="weighted_ce"),
        paired_ce=dict(c3, sentiment_loss="ce"),
    )


def evaluation(support="full", stress="none"):
    return [f"evaluation-{support}-{stress}{end}" for end in (".json", "-predictions.json")]


def candidate_run(a, name, seed):
    if name == BALANCED:
        return balanced(a, seed) / "TCVA_full"
    parent = a.paper / name / f"seed-{seed}"
    return parent / read(parent / "completed.json")["attempt"]


def dev_evidence(a, name, seed, hashes):
    """Dev score of one finished candidate. Never opens its test results."""
    model, loss = CANDIDATES[name]
    run = candidate_run(a, name, seed)
    cfg = validate_data(run, seed, hashes)
    reference = validate_data(candidate_run(a, BALANCED, seed), seed, hashes)
    (c4,) = read_selection(balanced(a, seed) / "vnscl/locked.json")["models"]["C4"]
    require(
        cfg["sentiment_loss"] == loss
        and cfg["variant"] == "F5"
        and cfg["epochs"] == 8
        and cfg["aspect_attention"]
        and cfg["disable_image"] == cfg["disable_roi"] == (model == "TCVA_text_only")
        and all(cfg.get(k) == reference.get(k) for k in (cfg.keys() | reference.keys()) - VARYING)
        and read(run / "text_transfer.json")["sha256"] == c4["checkpoint"],
        run,
    )
    if name != BALANCED:
        receipt = read(run.parent / "completed.json")
        require(all(file_hash(run / k) == v for k, v in receipt["files"].items()), run)
    best = best_dev(run, 8)
    return dict(
        model=model,
        loss=loss,
        seed=seed,
        epoch=best["epoch"],
        dev_f1=best["f_score"],
        checkpoint=file_hash(run / "best_model.pth"),
    )


def select(a, hashes):
    """Freeze the loss with the best dev F1 averaged over both models and all seeds."""
    rows = [dev_evidence(a, name, s, hashes) for name in CANDIDATES for s in SEEDS]
    loss = select_loss({(r["model"], r["loss"], r["seed"]): dict(f_score=r["dev_f1"]) for r in rows})
    lock = dict(
        loss=loss,
        rule="highest mean dev F1 over both models and all seeds; ties keep the earlier loss",
        data=hashes,
        mean_dev_f1={k: mean(r["dev_f1"] for r in rows if r["loss"] == k) for k in LOSSES},
        runs=rows,
        test_already_scored=[BALANCED],
    )
    path = a.paper / "loss_selection.json"
    if path.exists():
        require(read(path) == dict(lock=lock, sha256=digest(lock)), f"{path} no longer matches dev")
    else:
        for name in CANDIDATES:
            for s in SEEDS:
                if name != BALANCED and (candidate_run(a, name, s) / evaluation()[0]).exists():
                    raise ValueError(f"{name} seed {s} scored test before selection, use a new --paper")
        save(path, dict(lock=lock, sha256=digest(lock)))
    print("Common loss chosen on dev:", loss, json.dumps(lock["mean_dev_f1"]), flush=True)


def selected_loss(a, hashes):
    """Return (loss, identity) that every TCVA test evaluation must use."""
    path = a.paper / "loss_selection.json"
    if a.fixed_loss:
        if path.exists():
            raise ValueError(f"{path} already chose a loss on dev, omit --fixed_loss or use a new --paper")
        return FIXED, f"fixed-{FIXED}"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run bash train_paper.sh select first")
    doc = read(path)
    require(digest(doc["lock"]) == doc["sha256"] and doc["lock"]["data"] == hashes, path)
    for row in doc["lock"]["runs"]:
        run = candidate_run(a, f"{row['model']}_{row['loss']}", row["seed"])
        require(file_hash(run / "best_model.pth") == row["checkpoint"], run)
    return doc["lock"]["loss"], doc["sha256"]


def score_test(a, name, seed, hashes, selection):
    """Score a candidate on test once the loss is frozen."""
    if name == BALANCED:
        tcva_result(balanced(a, seed), seed, hashes["test"])
        return
    run = candidate_run(a, name, seed)
    marker = run.parent / "tested.json"
    if not marker.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "run_TCVA.py"), "--output_dir", str(run), "--evaluate_only"],
            cwd=ROOT,
            check=True,
        )
        validate_eval(run, hashes, seed)
        save(marker, dict(selection=selection, files={k: file_hash(run / k) for k in evaluation()}))
    check_test(run, selection)


def check_test(run, selection):
    saved = read(run.parent / "tested.json")
    require(
        saved["selection"] == selection
        and all(file_hash(run / k) == v for k, v in saved["files"].items()),
        run,
    )


def train_controls(a, seed, lock):
    args = argparse.Namespace(**vars(a))
    args.output_root = a.paper / "controls"
    args.seed = seed
    exp = Experiment(args)
    exp.freeze(controls(lock))
    suite = exp.suite("test")
    for (item,) in read_selection(exp.root / "locked.json")["models"].values():
        run = Path(item["run"])
        if file_hash(run / f"seed_{seed}_text_only_model.pth") != item["checkpoint"]:
            raise ValueError(f"Changed checkpoint {run}")
        if not (run / "test_suite.json").exists():
            exp.execute(item["config"], seed, run, "test", suite)


def train(a, name, seed, hashes, loss=FIXED):
    parent = a.paper / name / f"seed-{seed}"
    parent.mkdir(parents=True, exist_ok=True)
    receipt = parent / "completed.json"
    existing = read(receipt) if receipt.exists() else None
    dest = parent / (existing["attempt"] if existing else f"attempt-{time.time_ns()}")
    cmd = command(a, name, seed, dest, loss)
    identity = dict(command=cmd, data=hashes, runner=file_hash(Path(cmd[1])))
    if "--c4_lock" in cmd:
        identity["lock"] = file_hash(balanced(a, seed) / "vnscl/locked.json")
    if existing:
        if existing["identity"] != identity or any(
            file_hash(dest / k) != v for k, v in existing["files"].items()
        ):
            raise ValueError(f"Changed experiment or artifact in {parent}, use a new --paper")
        print("Reuse", dest, flush=True)
        return
    start = time.monotonic()
    print("Train", dest, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    files = ["run_config.json"]
    if name in FCMF:
        files += [
            "test_predictions.jsonl",
            *[f"seed_{seed}_{x}_model.pth" for x in ("fcmf", "resimg", "resroi")],
        ]
    else:
        files += (
            ["dev_results.jsonl", "dev_predictions.json"] if name in CANDIDATES else evaluation()
        )
        files += [
            "best_model.pth",
            "cnn_states.pth",
            "text_transfer.json",
            "data_audit.json",
        ]
    save(
        receipt,
        dict(
            attempt=dest.name,
            identity=identity,
            seconds=time.monotonic() - start,
            files={k: file_hash(dest / k) for k in files},
        ),
    )


def evaluate(a, seed, hashes, loss=FIXED, selection=None):
    name = candidate("F5", loss)
    run = candidate_run(a, name, seed)
    score_test(a, name, seed, hashes, selection)
    marker = a.paper / f"stress-{seed}.json"
    identity = {
        k: file_hash(run / k)
        for k in (
            "best_model.pth",
            "cnn_states.pth",
            "run_config.json",
            "evaluation-full-none.json",
        )
    }
    identity["runner"] = file_hash(ROOT / "run_TCVA.py")
    saved = read(marker) if marker.exists() else {}
    if saved.get("identity") != identity:
        saved = dict(identity=identity, results={})
    for support, stress in STRESS:
        stem = f"evaluation-{support}-{stress}"
        paths = [run / name for name in evaluation(support, stress)]
        if not all(p.is_file() for p in paths) or saved["results"].get(stem) != [
            file_hash(p) for p in paths
        ]:
            subprocess.run(
                [
                    sys.executable,
                    ROOT / "run_TCVA.py",
                    "--output_dir",
                    str(run),
                    "--evaluate_only",
                    "--support",
                    support,
                    "--stress",
                    stress,
                ],
                cwd=ROOT,
                check=True,
            )
        validate_eval(run, hashes, seed, support, stress)
        saved["results"][stem] = [file_hash(p) for p in paths]
        save(marker, saved)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["audit", "plan", "select", "train", "evaluate", "report", "all"])
    for key, default in dict(
        data_dir=ROOT,
        image_dir="image/image",
        model="phobert-base-v2",
        xlmr="xlm-roberta-base",
        vncorenlp="VnCoreNLP-master",
        output_root="output/VN_SCL_TCVA_balanced",
        paper="output/paper_study",
        text_root="output/Phobert_text_only/baselines/text_only-text_img_label",
        noise="output/noise_official",
    ).items():
        p.add_argument("--" + key, type=Path, default=Path(default))
    p.add_argument("--extended", action="store_true")
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--only", choices=[*FCMF, *CORE, *VARIANTS, *EXTRA, *CANDIDATES, "controls"])
    p.add_argument(
        "--fixed_loss",
        action="store_true",
        help=f"Skip dev loss selection and use {FIXED} for every TCVA model",
    )
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if a.only and a.stage not in ("plan", "select", "train"):
        p.error("--only is for select/train/plan")
    if a.seed is not None and a.stage not in ("plan", "select", "train", "evaluate"):
        p.error("Full reports require all three seeds")
    if a.stage == "select" and (a.fixed_loss or a.only and a.only not in CANDIDATES):
        p.error("select trains loss candidates only and cannot be used with --fixed_loss")
    seeds = SEEDS if a.seed is None else (a.seed,)
    with_controls = a.only in (None, "controls")

    def planned(loss):
        if a.only:
            return [] if a.only == "controls" else [a.only]
        return models(a.extended, loss)

    if a.stage == "plan":
        lock = a.paper / "loss_selection.json"
        loss = FIXED if a.fixed_loss or not lock.exists() else read(lock)["lock"]["loss"]
        names = planned(loss)
        # Loss candidates are trained once, by select, and reused by train.
        needed = {candidate(n, loss) or n for n in names}
        if not a.only and not a.fixed_loss:
            needed |= set(CANDIDATES)
        needed.discard(BALANCED)
        print(
            json.dumps(
                dict(
                    seeds=seeds,
                    loss=loss if a.fixed_loss or lock.exists() else "chosen on dev by select",
                    loss_candidates=[] if a.fixed_loss else list(CANDIDATES),
                    models=names,
                    controls=CONTROLS if with_controls else [],
                    train_count=len(seeds) * (len(needed) + 2 * with_controls),
                    stress=STRESS,
                ),
                indent=2,
            )
        )
        return
    hashes = {k: file_hash(a.data_dir / f"{k}.json") for k in ("train", "dev", "test")}
    a.paper.mkdir(parents=True, exist_ok=True)
    if a.stage in ("audit", "all", "report"):
        status = audit(a, hashes, SEEDS)
        save(a.paper / "audit.json", status)
        print(json.dumps(status, indent=2))
        if a.stage == "audit":
            return int(any(v != "ok" for v in status.values()))
        aggregate(a)
    os.environ.setdefault("TORCH_HOME", str(ROOT / "pretrained/torch"))
    if a.stage in ("select", "all") and not a.fixed_loss:
        todo = [a.only] if a.only else list(CANDIDATES)
        for s in seeds:
            validate_selection(balanced(a, s), a.data_dir, s)
            for name in todo:
                if name != BALANCED:
                    train(a, name, s, hashes)
        missing = [
            f"{name}/seed-{s}"
            for name in CANDIDATES
            for s in SEEDS
            if not (
                balanced(a, s) / "TCVA_full/best_model.pth"
                if name == BALANCED
                else a.paper / name / f"seed-{s}/completed.json"
            ).is_file()
        ]
        if missing:
            print("Loss not chosen yet, unfinished candidates:", *missing, sep="\n  ")
            return 0
        select(a, hashes)
        if a.stage == "select":
            return 0
    loss, selection = selected_loss(a, hashes)
    names = planned(loss)
    if a.stage in ("train", "all"):
        locks = {}
        if with_controls or any(n not in FCMF and n != "F0" for n in names):
            for s in seeds:
                locks[s] = validate_selection(balanced(a, s), a.data_dir, s)
                text_results(hashes["test"], locks[s])
                if with_controls:
                    controls(locks[s])
        for name in names:
            key = candidate(name, loss)
            for s in seeds:
                if key != BALANCED:
                    train(a, key or name, s, hashes, loss)
                if key:
                    score_test(a, key, s, hashes, selection)
        if with_controls:
            for s in seeds:
                train_controls(a, s, locks[s])
    if a.stage in ("evaluate", "all"):
        for s in seeds:
            evaluate(a, s, hashes, loss, selection)
    if a.stage in ("report", "all"):

        def locate(name, seed):
            """Verified run folder and process seconds of one reported model."""
            key = candidate(name, loss)
            if key == BALANCED:
                tcva_result(balanced(a, seed), seed, hashes["test"])
                return candidate_run(a, key, seed), None
            parent = a.paper / (key or name) / f"seed-{seed}"
            receipt = read(parent / "completed.json")
            run = parent / receipt["attempt"]
            identity = receipt["identity"]
            require(
                identity["command"] == command(a, key or name, seed, run, loss)
                and identity["data"] == hashes
                and all(file_hash(run / k) == v for k, v in receipt["files"].items()),
                run,
            )
            if "lock" in identity:
                lock = balanced(a, seed) / "vnscl/locked.json"
                (c4,) = read_selection(lock)["models"]["C4"]
                require(
                    identity["lock"] == file_hash(lock)
                    and read(run / "text_transfer.json")["sha256"] == c4["checkpoint"],
                    run,
                )
            if key:
                check_test(run, selection)
            return run, receipt["seconds"]

        report(a, hashes, SEEDS, names, controls, STRESS, locate, FCMF)
        return int(any(v != "ok" for v in status.values()))


if __name__ == "__main__":
    sys.exit(main())
