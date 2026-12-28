"""Read-only verification of copied VN_SCL runs and prediction diagnostics."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from baseline_data import ASPECTS, audit, labels_for, read_split
from TCVA_losses import loss_policy
from phobert_common.config import file_hash
from research_protocol import VERSION
from run_vnscl_c0_c4 import check_pair, write_csv
from vnscl_metrics import read, read_selection, retention, save, validate_suite


def matrix(y, pred):
    if y.shape != pred.shape or np.any((pred < 0) | (pred > 3)):
        raise ValueError("Invalid predictions")
    return np.bincount(4 * y + pred, minlength=16).reshape(4, 4)


def diagnostics(cm):
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = cm.diagonal()
    f1 = 2 * tp / np.maximum(1, support + predicted)
    return dict(
        support=int(support[2]),
        fp=int(predicted[2] - tp[2]),
        fn=int(support[2] - tp[2]),
        precision=float(tp[2] / max(1, predicted[2])),
        recall=float(tp[2] / max(1, support[2])),
        neutral=float(f1[2]),
        negative=float(f1[1]),
        macro=float(f1.mean()),
    )


def inspect_suite(run, split, cases, source, y, model, seed):
    report = read(run / f"{split}_suite.json")
    if (
        report["metric_protocol"] != VERSION
        or report["source_sha256"] != source
        or report["split"] != split
        or report["label_field"] != "text_label"
        or set(report["cases"]) != set(cases)
    ):
        raise ValueError("Suite mismatch")
    rows = []
    rates = []
    scores = {}
    for name in ["clean", *cases]:
        prefix = split if name == "clean" else f"{split}-{name}"
        record = report["clean"] if name == "clean" else report["cases"][name]
        if name != "clean" and record["sha256"] != cases[name]["sha256"]:
            raise ValueError("Case mismatch")
        with (run / f"{prefix}_predictions.jsonl").open(encoding="utf8") as stream:
            samples = [json.loads(line) for line in stream]
        if len(samples) != len(y) or any(
            r["sample_index"] != i for i, r in enumerate(samples)
        ):
            raise ValueError("Sample alignment mismatch")

        def array(field):
            return np.array([[r[field][a] for a in ASPECTS] for r in samples])

        if not np.array_equal(array("truth"), y):
            raise ValueError("Truth mismatch")
        pred = array("predictions")
        if name == "clean":
            clean = pred
        else:
            rates.append(retention(y, clean, pred))
        for j, a in enumerate(ASPECTS):
            cm = matrix(y[:, j], pred[:, j])
            if cm.tolist() != record["class_details"][a]["confusion_matrix"]:
                raise ValueError(f"Confusion mismatch {prefix} {a}")
            rows.append(
                dict(
                    model=model,
                    seed=seed,
                    split=split,
                    condition=name,
                    aspect=a,
                    **diagnostics(cm),
                    **{
                        f"true{i}_pred{k}": int(cm[i, k])
                        for i in range(4)
                        for k in range(4)
                    },
                )
            )
        scores[name] = mean(r["macro"] for r in rows[-len(ASPECTS) :])
    s = report["summary"]
    noisy = mean(scores[k] for k in cases)
    expected = dict(
        clean=scores["clean"],
        noisy=noisy,
        score=(scores["clean"] + noisy) / 2,
        drop=scores["clean"] - noisy,
    )
    for key in rates[0]:
        n = sum(r[key]["eligible"] for r in rates)
        expected[key] = sum(r[key]["count"] for r in rates) / n if n else None
    for kind in {v["kind"] for v in cases.values()}:
        expected["drop_" + kind] = scores["clean"] - mean(
            scores[k] for k, v in cases.items() if v["kind"] == kind
        )
    for key, val in expected.items():
        if val != s[key] and (
            val is None or s[key] is None or abs(val - s[key]) > 1e-9
        ):
            raise ValueError(f"Wrong summary {key}")
    for field in ("negative", "neutral"):
        expected[field] = mean(r[field] for r in rows if r["condition"] == "clean")
    return rows, expected


def inferred_neutral(path, test, seed, out):
    """Recover counts only where the historical CSV uniquely determines them."""
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            a = row["aspect"]
            if a not in ASPECTS or row["sentiment"] != "Neutral":
                continue
            n = test["class_counts"][a].get(2, 0)
            p, r = (float(row[f"{k}_seed_{seed}"]) for k in ("precision", "recall"))
            tp = round(n * r)
            predicted = round(tp / p) if p and tp else None
            if abs(n * r - tp) > 1e-7 or (predicted and abs(predicted * p - tp) > 1e-7):
                raise ValueError("Historical rates incompatible with test support")
            rows.append(
                dict(
                    model=row["model"],
                    aspect=a,
                    support=n,
                    tp=tp,
                    fp=predicted - tp if predicted else None,
                    fn=n - tp,
                    source="inferred from clean_metrics.csv",
                )
            )
    if rows:
        write_csv(out / "inferred_clean_neutral.csv", rows)


def verify(path, data, out):
    root = path.parent
    lock = read_selection(path)
    exp = lock["experiment"]
    seed = exp["seed"]
    out.mkdir(parents=True, exist_ok=True)
    splits = audit(data)["splits"]
    save(out / "distribution.json", splits)
    weights = {
        kind: loss_policy(splits["train"], kind)["class_weights"]
        for kind in ("weighted_ce", "sqrt_ce", "capped_ce")
    }
    write_csv(
        out / "neutral_weights.csv",
        [
            dict(
                aspect=a,
                **{
                    s: split["class_counts"][a].get(2, 0) for s, split in splits.items()
                },
                **{k: v[i][2] for k, v in weights.items()},
            )
            for i, a in enumerate(ASPECTS)
        ],
    )
    if (
        exp != read(root / "experiment.json")
        or exp["metric"] != VERSION
        or any(exp["data"][k] != splits[k]["sha256"] for k in ("train", "dev"))
    ):
        raise ValueError("Experiment mismatch")
    suites = {}
    for split in ("dev", "test"):
        folder = root / f"{split}_benchmark"
        if (
            file_hash(folder / "manifest.json")
            != (root / f"{split}_benchmark.sha256").read_text().strip()
        ):
            raise ValueError("Benchmark fingerprint mismatch")
        src = data / f"{split}.json"
        suites[split] = (
            validate_suite(folder, src, split),
            splits[split]["sha256"],
            np.array([labels_for(r) for r in read_split(src)]),
        )
    if (root / "clean_metrics.csv").exists():
        inferred_neutral(root / "clean_metrics.csv", splits["test"], seed, out)
    configs, problems, rows, results = {}, {}, [], []
    for model, items in lock["models"].items():
        (item,) = items
        cfg = configs[model] = item["config"]
        local = Path(item["run"].replace(chr(92), "/"))
        run = root / "runs" / local.parent.name / local.name
        errors = []
        if not run.is_dir():
            problems[model] = ["Missing run " + str(run)]
            continue
        try:
            saved = read(run / "run_config.json")
            if (
                item["seed"] != seed
                or saved["seed"] != seed
                or not saved["dev_only"]
                or any(saved[k] != v for k, v in cfg.items())
            ):
                errors.append("Configuration mismatch")
            checkpoint = run / f"seed_{seed}_text_only_model.pth"
            if not checkpoint.exists() or file_hash(checkpoint) != item["checkpoint"]:
                errors.append("Missing or mismatched checkpoint")
            for split, args in suites.items():
                detail, metrics = inspect_suite(run, split, *args, model, seed)
                rows.extend(detail)
                if split == "test":
                    results.append(dict(model=model, seed=seed, **metrics))
        except (OSError, ValueError, KeyError, TypeError) as e:
            errors.append(str(e))
        if errors:
            problems[model] = errors
    check_pair(configs)
    if rows:
        for row in rows:
            row["verified"] = row["model"] not in problems
        write_csv(out / "confusion.csv", rows)
        write_csv(
            out / "focus.csv",
            [r for r in rows if r["aspect"] in ("Public_area", "Location", "Room")],
        )
        clean = {
            (r["model"], r["split"], r["aspect"]): r
            for r in rows
            if r["condition"] == "clean"
        }
        changes = []
        for r in rows:
            m, s, a = r["model"], r["split"], r["aspect"]
            ref = "C0" if r["condition"] == "clean" else m
            if (ref, s, a) not in clean or (ref == m and r["condition"] == "clean"):
                continue
            baseline = clean[ref, s, a]
            changes.append(
                dict(
                    model=m,
                    split=s,
                    aspect=a,
                    condition=r["condition"],
                    reference=ref + " clean",
                    verified=r["verified"] and baseline["verified"],
                    **{
                        k: r[k] - baseline[k]
                        for k in ("fp", "fn", "neutral", "negative", "macro")
                    },
                )
            )
        if changes:
            write_csv(out / "effects.csv", changes)
    save(out / "verification.json", dict(seed=seed, errors=problems, configs=configs))
    if problems:
        raise ValueError(f"Incomplete seed {seed}: {problems}")
    return configs, results
