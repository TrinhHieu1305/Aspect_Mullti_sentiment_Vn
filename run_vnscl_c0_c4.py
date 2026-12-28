"""Sequential, dev-only VN_SCL selection followed by locked historical evaluation."""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from baseline_data import ASPECTS, read_split
from phobert_common.config import digest, file_hash
from phobert_common.preprocessing.augmentation import KINDS
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3
from phobert_common.preprocessing.vietnamese import normalize, profile_normalizer
from research_protocol import VERSION
from robustness_benchmark import build
from vnscl_metrics import read, read_selection, save, validate_suite

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2, 3, 4)
ORDER = ("C0", "C3", "C4", "C1", "C2")
GROUPS = ["negation", "intensity", "emoji", "punctuation", "surface", "length"]
BASE = dict(
    noise_normalization="off",
    normalization_profile="full",
    linguistic_features=False,
    feature_groups=GROUPS,
    feature_residual_limit=0.5,
    zero_init_feature_residual=False,
    consistency_learning=False,
    pair_strategy="normalized_surface",
    guard_pairs=False,
    noise_probability=0.5,
    noise_severity=0.3,
    noise_kinds=["teencode"],
    clean_ce_weight=0.5,
    consistency_weight=0.0,
    consistency_temperature=1.0,
    consistency_warmup_epochs=0,
    label_field="text_label",
    sentiment_loss="ce",
    num_train_epochs=8,
    learning_rate=3e-5,
    train_batch_size=8,
    gradient_accumulation_steps=8,
    eval_batch_size=1,
)


def fixed_configs(path, data):
    lock = read_selection(path)
    identity = lock["experiment"]
    if identity["metric"] != VERSION or identity["data"] != data:
        raise ValueError("Incompatible source data or metric")
    if set(lock["models"]) != set(ORDER):
        raise ValueError("Expected C0-C4")
    configs = {}
    for model in ORDER:
        (item,) = lock["models"][model]
        cfg = item["config"]
        if item["seed"] != identity["seed"] or set(cfg) - {"focal_gamma"} != set(BASE):
            raise ValueError("Unexpected seed or training options")
        configs[model] = cfg
    check_pair(configs)
    return configs


def check_pair(configs):
    c3, c4 = configs["C3"], configs["C4"]
    allowed = {
        "consistency_weight",
        "consistency_temperature",
        "consistency_warmup_epochs",
    }
    if (
        not c3["consistency_learning"]
        or c3["consistency_weight"] != 0
        or not c4["consistency_weight"] > 0
        or any(c3.get(k) != c4.get(k) for k in (c3.keys() | c4.keys()) - allowed)
    ):
        raise ValueError("Invalid C3/C4 ablation")


def candidates(stage, parent):
    if stage == "C1":
        return [
            dict(parent, noise_normalization="rules_v3", normalization_profile=p)
            for p in ("full", "conservative", "extended", "robust_v3")
        ]
    if stage == "C2":
        return [
            dict(
                parent,
                linguistic_features=True,
                feature_groups=GROUPS[:n],
                feature_residual_limit=limit,
                zero_init_feature_residual=limit != 0.5,
            )
            for n, limit in [(6, 0.5), (6, 0.2), (6, 0.1), (3, 0.2), (4, 0.2)]
        ]
    if stage == "C3_noise":
        paired = dict(
            parent,
            consistency_learning=True,
            guard_pairs=True,
            sentiment_loss="weighted_ce",
        )
        return [paired] + [
            dict(paired, noise_probability=1.0, noise_severity=s, noise_kinds=list(k))
            for k in (KINDS, KINDS[:3])
            for s in (0.3, 0.5)
        ]
    if stage == "C3":
        return [dict(parent, clean_ce_weight=w) for w in (0.5, 0.6, 0.7)]
    if stage == "C4_js":
        return [dict(parent, consistency_weight=w) for w in (1.0, 0.25, 0.5, 2.0)]
    if stage == "C4":
        return [parent, dict(parent, consistency_warmup_epochs=2)]
    raise ValueError(stage)


def flags(config):
    result = []
    for key, value in config.items():
        if value is False:
            continue
        result.append("--" + key)
        if value is not True:
            result.extend(map(str, value if isinstance(value, list) else [value]))
    return result


def averages(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        result[key] = mean(values) if None not in values else None
    return result


def eligible(row, reference):
    return all(
        row[k] is not None
        and reference[k] is not None
        and row[k] <= reference[k] + 0.005
        for k in ("missing", "flip")
    )


def choose(options, reference, evaluate):
    """First option is the stage's unchanged policy, including in fallback."""

    baseline = evaluate(reference)
    screening = [dict(config=c, metrics=evaluate(c)) for c in options]

    def rank(candidate):
        result = candidate["metrics"]
        return eligible(result, baseline), result["score"], result["clean"]

    confirmed = sorted(screening, key=rank, reverse=True)[:2]
    valid = [r for r in confirmed if eligible(r["metrics"], baseline)]
    winner = (
        max(valid, key=lambda r: (r["metrics"]["score"], r["metrics"]["clean"]))
        if valid
        else None
    )
    selected = winner["config"] if winner else options[0]
    return dict(
        selected=selected,
        fallback=not valid,
        reference=baseline,
        confirmed=confirmed,
        screening=screening,
        metrics=winner["metrics"] if winner else screening[0]["metrics"],
    )


def rule_errors(data_dir, baseline, candidate, profile):
    normalizer = profile_normalizer(VietnameseNormalizerV3(), profile)
    rows = read_split(data_dir / "dev.json")
    counts, examples = Counter(), []
    with (
        (baseline / "dev_predictions.jsonl").open(encoding="utf-8") as a,
        (candidate / "dev_predictions.jsonl").open(encoding="utf-8") as b,
    ):
        for i, (raw, x, y) in enumerate(zip(rows, a, b, strict=True)):
            before, after = json.loads(x), json.loads(y)
            if (
                before["truth"] != after["truth"]
                or before["sample_index"] != i
                or after["sample_index"] != i
            ):
                raise ValueError("Unaligned dev predictions")
            errors = [
                k
                for k in ASPECTS
                if before["predictions"][k] == before["truth"][k]
                and after["predictions"][k] != before["truth"][k]
            ]
            if errors:
                edits = normalizer.inspect(normalize(raw["comment"] or ""))["edits"]
                rules = sorted({e["rule_id"] for e in edits}) or ["unchanged"]
                counts.update({r: len(errors) for r in rules})
                examples.append(dict(index=i, aspects=errors, rules=rules))
    save(
        candidate / "dev_rule_errors.json",
        dict(cooccurrences=counts, examples=examples),
    )


class Experiment:
    def __init__(self, args):
        self.seed = args.seed
        self.root = args.output_root.resolve() / f"seed-{self.seed}" / "vnscl"
        self.data = args.data_dir.resolve()
        self.common = dict(
            data_dir=str(self.data),
            pretrained_model=str(args.model.resolve()),
            vncorenlp_dir=str(args.vncorenlp.resolve()),
            text_cache_dir=str(self.root / "cache"),
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.runs = {}
        sources = [
            ROOT / name
            for name in (
                "run_text_only.py",
                "text_only.py",
                "linguistic_features.py",
                "linguistic_enhancement.py",
                "vnscl_metrics.py",
                "run_vnscl_c0_c4.py",
                "run_vnscl_study.py",
                "consistency_learning.py",
                "TCVA_losses.py",
                "robustness_benchmark.py",
                "phobert_common/preprocessing/augmentation.py",
                "baseline_data.py",
                "training_steps.py",
                "fcmf_text.py",
                "research_reporting.py",
                "configs/vnscl_test_sha256.json",
                "phobert_common/preprocessing/vietnamese.py",
                "phobert_common/preprocessing/normalization_v3.py",
                "phobert_common/preprocessing/resources/rules_v3.json",
                "phobert_common/preprocessing/restoration.py",
                "phobert_common/preprocessing/restoration_v3.py",
                "phobert_common/preprocessing/resources/restoration_v2.json",
            )
        ]
        self.identity = dict(
            seed=self.seed,
            common=self.common,
            metric=VERSION,
            code={p.name: file_hash(p) for p in sources},
            data={s: file_hash(self.data / f"{s}.json") for s in ("train", "dev")},
        )
        path = self.root / "experiment.json"
        if path.exists():
            if read(path) != self.identity:
                raise ValueError("Experiment changed. Use a new output directory.")
        elif any(self.root.iterdir()):
            raise FileExistsError("Use an empty output directory")
        else:
            save(path, self.identity)

    def suite(self, split):
        folder = self.root / f"{split}_benchmark"
        source = self.data / f"{split}.json"
        if not folder.exists():
            build(
                source,
                folder,
                seed=1730 if split == "dev" else 1729,
                label_field="text_label",
            )
        validate_suite(folder, source, split)
        fingerprint = self.root / f"{split}_benchmark.sha256"
        sha = file_hash(folder / "manifest.json")
        if fingerprint.exists() and fingerprint.read_text().strip() != sha:
            raise ValueError("Frozen suite changed")
        if not fingerprint.exists():
            fingerprint.write_text(sha, encoding="ascii")
        return folder

    def execute(self, cfg, seed, run, split, suite):
        effective = dict(
            self.common, **cfg, seed=seed, output_dir=str(run), score_suite=str(suite)
        )
        if split == "dev":
            effective.update(do_train=True, dev_only=True)
        else:
            effective.update(
                do_eval=True, selection_lock=str(self.root / "locked.json")
            )
        command = [sys.executable, str(ROOT / "run_text_only.py"), *flags(effective)]
        print(split, run, flush=True)
        subprocess.run(command, check=True)

    def train(self, cfg):
        seed = self.seed
        key = digest(cfg)[:16] + f"-seed-{seed}"
        if key in self.runs:
            return self.runs[key]
        parent = self.root / "runs" / key
        attempts = sorted(parent.glob("attempt-*"))
        run = attempts[-1] if attempts else None
        if (
            not run
            or not (run / "dev_suite.json").exists()
            or not (run / f"seed_{seed}_text_only_model.pth").is_file()
        ):
            run = parent / f"attempt-{len(attempts):04d}"
            run.mkdir(parents=True)
            self.execute(cfg, seed, run, "dev", self.root / "dev_benchmark")
        saved = read(run / "run_config.json")
        if (
            not saved.get("dev_only")
            or saved["seed"] != seed
            or any(saved[k] != v for k, v in cfg.items())
        ):
            raise ValueError("Run configuration mismatch")
        report = read(run / "dev_suite.json")
        if (
            report["split"] != "dev"
            or report["source_sha256"] != self.identity["data"]["dev"]
            or report["metric_protocol"] != VERSION
        ):
            raise ValueError("Unexpected dev run")
        if cfg["noise_normalization"] != "off" and not cfg["linguistic_features"]:
            rule_errors(
                self.data, self.train(BASE)[0], run, cfg["normalization_profile"]
            )
        entry = (run, report["summary"])
        self.runs[key] = entry
        save(parent / "manifest.json", dict(config=saved, dev=entry[1]))
        return entry

    def evaluate(self, cfg):
        return self.train(cfg)[1]

    def smoke(self):
        self.suite("dev")
        cfg = dict(
            BASE,
            noise_normalization="rules_v3",
            normalization_profile="extended",
            linguistic_features=True,
            feature_residual_limit=0.2,
            zero_init_feature_residual=True,
            consistency_learning=True,
            sentiment_loss="weighted_ce",
            guard_pairs=True,
            noise_probability=1.0,
            noise_severity=0.5,
            noise_kinds=list(KINDS),
            clean_ce_weight=0.6,
            consistency_weight=1.0,
            num_train_epochs=1,
        )
        run, _ = self.train(cfg)
        save(self.root / "smoke.json", dict(run=str(run), research_result=False))

    def select(self):
        path = self.root / "locked.json"
        if path.exists():
            raise FileExistsError("Selection already locked")
        self.smoke()
        self.evaluate(BASE)
        chosen = {"C0": BASE}
        parent = BASE
        for stage in ("C1", "C2", "C3_noise", "C3", "C4_js", "C4"):
            reference = chosen[f"C{int(stage[1])-1}"]
            result = choose(candidates(stage, parent), reference, self.evaluate)
            save(self.root / f"selection_{stage}.json", result)
            parent = result["selected"]
            if "_" not in stage:
                chosen[stage] = parent
        self.freeze(chosen)

    def freeze(self, chosen):
        path = self.root / "locked.json"
        if path.exists():
            previous = read_selection(path)
            if (
                previous["experiment"] != self.identity
                or {k: v[0]["config"] for k, v in previous["models"].items()} != chosen
            ):
                raise ValueError("Different selection already locked")
            return
        self.suite("dev")
        runs = {}
        for model, cfg in chosen.items():
            run, _ = self.train(cfg)
            runs[model] = [
                dict(
                    seed=self.seed,
                    run=str(run),
                    config=cfg,
                    checkpoint=file_hash(run / f"seed_{self.seed}_text_only_model.pth"),
                )
            ]
        lock = dict(experiment=self.identity, models=runs)
        save(path, dict(lock=lock, sha256=digest(lock)))

    def test(self):
        document = read(self.root / "locked.json")
        lock = document["lock"]
        if digest(lock) != document["sha256"] or lock["experiment"] != self.identity:
            raise ValueError("Selection lock mismatch")
        for runs in lock["models"].values():
            if [item["seed"] for item in runs] != [self.seed]:
                raise ValueError("Locked seed mismatch")
        suite = self.suite("test")
        rows = []
        for model, runs in lock["models"].items():
            for item in runs:
                run, seed = Path(item["run"]), item["seed"]
                if (
                    file_hash(run / f"seed_{seed}_text_only_model.pth")
                    != item["checkpoint"]
                ):
                    raise ValueError("Locked checkpoint changed")
                report = run / "test_suite.json"
                if not report.exists():
                    self.execute(item["config"], seed, run, "test", suite)
                result = read(report)
                if (
                    result["split"] != "test"
                    or result["metric_protocol"] != VERSION
                    or result["source_sha256"] != file_hash(self.data / "test.json")
                ):
                    raise ValueError("Test result mismatch")
                rows.append(dict(model=model, seed=seed, **result["summary"]))
        summarize(self.root, rows, (self.seed,))


def summarize(root, rows, seeds):
    models = {r["model"] for r in rows}
    if models not in (set(ORDER), {"C3", "C4"}):
        raise ValueError("Expected C0-C4 or the C3/C4 ablation")
    metrics = [k for k in rows[0] if k not in ("model", "seed")]
    summary = []
    previous = None
    for name in sorted(models):
        group = [r for r in rows if r["model"] == name]
        if [r["seed"] for r in group] != list(seeds):
            raise ValueError("Missing or duplicate seed")
        avg = averages([{k: r[k] for k in metrics} for r in group])
        row = dict(model=name)
        for k in metrics:
            row[k + "_mean"] = avg[k]
            row[k + "_std"] = (
                stdev(r[k] for r in group)
                if len(group) > 1 and avg[k] is not None
                else None
            )
            row[k + "_delta"] = (
                avg[k] - previous[k]
                if previous and avg[k] is not None and previous[k] is not None
                else None
            )
        summary.append(row)
        previous = avg
    for filename, values in (("seeds.csv", rows), ("summary.csv", summary)):
        write_csv(root / filename, values)
    if "C0" not in models:
        return
    c0, c4 = summary[0], summary[-1]
    checks = {
        "clean_above_c0": c4["clean_mean"] > c0["clean_mean"],
        "noisy_above_c0": c4["noisy_mean"] > c0["noisy_mean"],
        "drop_below_historical_c4": c4["drop_mean"] < 0.0139149642388511,
    }
    for rate in ("missing", "flip"):
        base, value = c0[rate + "_mean"], c4[rate + "_mean"]
        checks[rate + "_within_0.5pp_of_c0"] = (
            value <= base + 0.005 if base is not None and value is not None else None
        )
    save(root / "comparison.json", checks)


def write_csv(path, values):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data_dir", "model", "vncorenlp", "output_root"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--stage", choices=["smoke", "select", "test", "all"], default="all"
    )
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--fixed_config_from", type=Path, help="Source locked.json")
    args = parser.parse_args()
    exp = Experiment(args)
    from research_preflight import preflight

    status = preflight(
        exp.data, None, args.model, args.vncorenlp, text_only=True, dev_only=True
    )
    save(exp.root / "preflight.json", status)
    if status["errors"]:
        parser.error(" | ".join(status["errors"]))
    if args.stage == "smoke":
        exp.smoke()
    if args.fixed_config_from and args.stage != "smoke":
        configs = fixed_configs(args.fixed_config_from, exp.identity["data"])
        if args.stage == "test" and not (exp.root / "locked.json").exists():
            parser.error("First run --stage select to train and lock this seed")
        exp.freeze(configs)
    elif args.stage == "select" or (
        args.stage == "all" and not (exp.root / "locked.json").exists()
    ):
        exp.select()
    if args.stage in ("test", "all"):
        exp.test()


if __name__ == "__main__":
    main()
