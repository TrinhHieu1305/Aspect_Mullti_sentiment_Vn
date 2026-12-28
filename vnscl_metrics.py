"""Paired evaluation against frozen dev and historical test conditions."""

import json
from pathlib import Path
from statistics import mean

from baseline_data import ASPECTS
from phobert_common.config import file_hash, digest
from phobert_common.preprocessing.augmentation import KINDS
from research_reporting import write_predictions
from research_protocol import VERSION

PINS = Path(__file__).resolve().parent / "configs/vnscl_test_sha256.json"
RATES = ("missing", "flip", "preserved")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def local_run(folder, run):
    """Find a run whose lock was written on another machine, Linux or Windows.

    The recorded path wins when it exists. Callers still verify the checkpoint hash.
    """
    if not Path(run).is_dir():
        parts = run.replace("\\", "/").split("/")[-3:]
        copied = folder.joinpath(*parts)
        if parts[0] == "runs" and ".." not in parts and copied.is_dir():
            return str(copied)
    return run


def read_selection(path):
    doc = read(Path(path))
    lock = doc["lock"]
    if digest(lock) != doc["sha256"]:
        raise ValueError("Selection lock mismatch")
    folder = Path(path).resolve().parent
    for runs in lock["models"].values():
        for item in runs:
            if "run" in item:
                item["run"] = local_run(folder, item["run"])
    return lock


def locked_c4(path, seed):
    """Resolve only the chosen C4 for this seed, never a screening run."""
    lock = read_selection(path)
    items = [r for r in lock["models"]["C4"] if r["seed"] == seed]
    if len(items) != 1:
        raise ValueError("Expected exactly one locked C4 per seed")
    item = items[0]
    checkpoint = Path(item["run"]).resolve() / f"seed_{seed}_text_only_model.pth"
    return checkpoint, item, lock["experiment"]


def verify_selection(path, root, seed, config):
    lock = read_selection(path)
    for runs in lock["models"].values():
        for item in runs:
            if item["seed"] == seed and Path(item["run"]).resolve() == root:
                if file_hash(root / f"seed_{seed}_text_only_model.pth") == item[
                    "checkpoint"
                ] and all(config[k] == v for k, v in item["config"].items()):
                    return
    raise ValueError("Checkpoint is not in the locked dev selection")


def validate_suite(directory, source, split, label="text_label"):
    manifest = read(directory / "manifest.json")
    if (
        manifest["seed"] != {"dev": 1730, "test": 1729}[split]
        or manifest["target"] != label
        or manifest["source_sha256"] != file_hash(source)
    ):
        raise ValueError("Wrong split, seed or label for frozen suite")
    expected = {f"{k}-{s}" for k in KINDS for s in (0.1, 0.3, 0.5)}
    cases = {c["name"]: c for c in manifest["cases"] if c["kind"] != "clean"}
    if set(cases) != expected or len(manifest["cases"]) != 16:
        raise ValueError("Expected exactly 15 noisy conditions and one control")
    if split == "test":
        pins = read(PINS)
        if pins["source"] != manifest["source_sha256"] or pins["cases"] != {
            k: v["sha256"] for k, v in cases.items()
        }:
            raise ValueError("Historical benchmark mismatch")
    for name, case in cases.items():
        if (
            case["file"] != name + ".json"
            or name != f"{case['kind']}-{case['severity']}"
            or file_hash(directory / case["file"]) != case["sha256"]
        ):
            raise ValueError("Altered condition: " + name)
    return cases


def retention(y, clean, noisy):
    import numpy as np

    if y.shape != clean.shape or y.shape != noisy.shape:
        raise ValueError("Unaligned prediction arrays")
    present = (y != 0) & (clean != 0)
    correct = present & (y == clean)
    polar = correct & ((y == 1) | (y == 3))

    def ratio(condition, event):
        n = int(np.count_nonzero(condition))
        hits = int(np.count_nonzero(condition & event))
        return dict(count=hits, eligible=n, rate=hits / n if n else None)

    return dict(
        missing=ratio(present, noisy == 0),
        flip=ratio(polar, noisy == 4 - y),
        preserved=ratio(correct, noisy == y),
    )


def score_suite(root, directory, data_dir, split, predict, epoch, label):
    import numpy as np

    source = data_dir / f"{split}.json"
    cases = validate_suite(directory, source, split, label)
    clean, truth, original = predict(source)

    def matrix(batches):
        return np.column_stack([np.concatenate(batches[a]) for a in ASPECTS])

    y, base = matrix(truth), matrix(original)
    write_predictions(root, split, truth, original)
    results = {}
    for name, case in cases.items():
        record, labels, predicted = predict(directory / case["file"])
        if not np.array_equal(y, matrix(labels)):
            raise ValueError("Noisy labels differ from clean labels")
        p = matrix(predicted)
        write_predictions(root, f"{split}-{name}", labels, predicted)
        record.update(
            sha256=case["sha256"],
            kind=case["kind"],
            drop=clean["f_score"] - record["f_score"],
            retention=retention(y, base, p),
            aspect_retention={
                a: retention(y[:, i], base[:, i], p[:, i]) for i, a in enumerate(ASPECTS)
            },
        )
        results[name] = record
    noisy = mean(r["f_score"] for r in results.values())
    rates = {}
    for metric in RATES:
        counts = [r["retention"][metric] for r in results.values()]
        n = sum(c["eligible"] for c in counts)
        rates[metric] = sum(c["count"] for c in counts) / n if n else None
    summary = dict(
        clean=clean["f_score"],
        noisy=noisy,
        drop=clean["f_score"] - noisy,
        score=(clean["f_score"] + noisy) / 2,
        **rates,
    )
    for kind in KINDS:
        summary[f"drop_{kind}"] = mean(r["drop"] for r in results.values() if r["kind"] == kind)
    for a in ASPECTS:
        summary[f"clean_{a}"] = clean["aspects"][a][2]
        summary[f"noisy_{a}"] = mean(r["aspects"][a][2] for r in results.values())
    report = dict(
        split=split,
        epoch=epoch,
        checkpoint_selection="best_clean_dev",
        label_field=label,
        metric_protocol=VERSION,
        source_sha256=file_hash(source),
        summary=summary,
        clean=clean,
        cases=results,
    )
    save(root / f"{split}_suite.json", report)
    return report
