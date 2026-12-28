"""Validate paper inputs, recompute fixed-four metrics and pair differences by seed."""

import json
from pathlib import Path
from statistics import mean, stdev

from baseline_data import ASPECTS, labels_for, read_split
from phobert_common.config import file_hash
from research_protocol import VERSION
from research_reporting import metric_record
from run_balanced_research import validate_selection, text_results, tcva_result, write_metrics
from run_vnscl_c0_c4 import write_csv
from vnscl_metrics import read, read_selection

TARGET = "text_img_label"


def require(ok, location):
    if not ok:
        raise ValueError(f"Incompatible or incomplete result: {location}")


def score(rows, gold):
    require(len(rows) == len(gold) > 0, "test sample count")
    for i, (row, expected) in enumerate(zip(rows, gold)):
        require(
            row["sample_index"] == i
            and row["truth"] == expected
            and set(row["predictions"]) == set(ASPECTS)
            and all(v in range(4) for v in row["predictions"].values()),
            f"test row {i}",
        )
    return metric_record(
        *({a: [[r[key][a] for r in rows]] for a in ASPECTS} for key in ("truth", "predictions"))
    )


def gold_labels(a):
    return [
        dict(zip(ASPECTS, labels_for(row, TARGET))) for row in read_split(a.data_dir / "test.json")
    ]


def validate_data(run, seed, hashes):
    cfg = read(run / "run_config.json")
    data = read(run / "data_audit.json")
    require(
        cfg["seed"] == seed
        and cfg["label_field"] == data["label_field"] == TARGET
        and all(data["splits"][k]["sha256"] == v for k, v in hashes.items()),
        run,
    )
    return cfg


def baseline(run, seed, gold, hashes, encoder=None):
    if encoder:
        cfg = read(run / "run_config.json")
        require(
            cfg["seed"] == seed
            and cfg["label_field"] == TARGET
            and cfg["fixed_four"]
            and cfg["text_encoder"] == encoder
            and cfg["fusion_mode"] == "baseline",
            run,
        )
    else:
        cfg = validate_data(run, seed, hashes)
        require(
            cfg["metric_protocol"] == VERSION
            and not cfg.get("linguistic_features")
            and cfg["noise_normalization"] == "off",
            run,
        )
    with (run / "test_predictions.jsonl").open(encoding="utf-8") as f:
        return score([json.loads(line) for line in f], gold)


def validate_eval(run, hashes, seed, support="full", stress="none"):
    cfg = validate_data(run, seed, hashes)
    name = f"evaluation-{support}-{stress}"
    record = read(run / (name + ".json"))
    require(
        record["label_field"] == TARGET
        and record["metric_protocol"] == VERSION
        and record["split"] == "test"
        and record["source_sha256"] == hashes["test"]
        and record["support"] == support
        and record["stress"] == stress
        and record["variant"] == cfg["variant"]
        and record["checkpoint_selection"] == "best_dev"
        and record["epoch"] == read(run / "evaluation-full-none.json")["epoch"],
        run / name,
    )
    return record, read(run / (name + "-predictions.json"))


def check_noise(root, hashes):
    state = read(root / "pipeline_status.json")
    levels = (0, 10, 30, 50, 100)
    expected = {f"train-{l:03}-{s}" for l in levels for s in range(3)}
    expected.update(f"eval-{l:03}-{s}-{t:03}" for l in levels for s in range(3) for t in levels)
    require(
        state["identity"]["data"] == hashes
        and len(state["tasks"]) == len(expected)
        and {row["id"] for row in state["tasks"]} == expected,
        root,
    )
    pending = [row["id"] for row in state["tasks"] if row.get("status") != "complete"]
    require(not pending, f"{len(pending)}/90 unfinished noise tasks: {pending[:3]}")
    for row in state["tasks"]:
        require(row.get("artifacts"), row["id"])
        for path, sha in row["artifacts"].items():
            local = root / Path(path).relative_to(Path(row["run"]).parent.parent)
            require(file_hash(local) == sha, local)


def audit_text(root, seed, hashes, out):
    # Linux paths in copied locks are historical. Resolve only the local run suffix
    # for inspection and verify the bytes without rewriting the original lock.
    path = root / "vnscl/locked.json"
    lock = read_selection(path)
    info = lock["experiment"]
    require(
        info["seed"] == seed
        and info["metric"] == VERSION
        and info["data"] == {k: hashes[k] for k in ("train", "dev")},
        path,
    )
    for name in ("C0", "C1", "C2", "C3", "C4"):
        (item,) = lock["models"][name]
        suffix = Path(item["run"]).parts[-3:]
        require(item["seed"] == seed and suffix[0] == "runs" and ".." not in suffix, path)
        run = path.parent.joinpath(*suffix)
        require(file_hash(run / f"seed_{seed}_text_only_model.pth") == item["checkpoint"], run)
        item["run"] = str(run)
    records, rows = text_results(hashes["test"], lock)
    write_metrics(out / f"vnscl_seed_{seed}.csv", records, "text_label", (seed,))
    write_csv(out / f"noise_seed_{seed}.csv", rows)


def audit(a, hashes, seeds):
    status = {}
    gold = gold_labels(a)
    verified = {}

    def check(name, fn):
        try:
            result = fn()
            status[name] = "ok"
            return result
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            status[name] = str(exc)

    for seed in seeds:
        root = a.output_root / f"seed-{seed}"
        check(f"VN_SCL/{seed}", lambda: audit_text(root, seed, hashes, a.paper))
        check(f"TCVA_full/{seed}", lambda: tcva_result(root, seed, hashes["test"]))
        result = check(
            f"PhoBERT/{seed}", lambda: baseline(a.text_root / f"seed-{seed}", seed, gold, hashes)
        )
        if result:
            verified[seed] = result
    if set(verified) == set(seeds):
        write_metrics(a.paper / "phobert.csv", {"PhoBERT": verified}, TARGET, seeds)
    check("noise", lambda: check_noise(a.noise, hashes))
    return status


def paired(rows, seeds):
    groups = {}
    for row in rows:
        key = (row["comparison"], row["aspect"], row["metric"])
        values = groups.setdefault(key, {})
        require(row["seed"] not in values, key)
        values[row["seed"]] = row["value"]
    for key, values in groups.items():
        require(set(values) == set(seeds), key)
        scores = list(values.values())
        valid = None not in scores
        yield dict(
            comparison=key[0],
            aspect=key[1],
            metric=key[2],
            **{f"seed_{s}": values[s] for s in seeds},
            mean=mean(scores) if valid else None,
            std=stdev(scores) if valid else None,
        )


def resources(run, name, seed, seconds=None):
    path = run / "dev_results.jsonl"
    rows = (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )
    result = dict(model=name, seed=seed, process_seconds=seconds)
    for k, op in (
        ("train_seconds", sum),
        ("peak_train_memory_mb", max),
        ("trainable_parameters", max),
    ):
        if rows and all(r.get(k) is not None for r in rows):
            result[k] = op(r[k] for r in rows)
    return result


def report(a, hashes, seeds, names, controls, stress_cases, locate, encoders):
    gold = gold_labels(a)
    text, visual, differences, costs = {}, {}, [], []
    for seed in seeds:

        def add(name, aspect, metric, value):
            differences.append(
                dict(comparison=name, aspect=aspect, metric=metric, seed=seed, value=value)
            )

        base = a.output_root / f"seed-{seed}"
        lock = validate_selection(base, a.data_dir, seed)
        ctrl = read_selection(a.paper / f"controls/seed-{seed}/vnscl/locked.json")
        require(
            {k: v[0]["config"] for k, v in ctrl["models"].items()} == controls(lock)
            and ctrl["experiment"]["data"] == lock["experiment"]["data"],
            "control selection",
        )
        for name, (item,) in {**lock["models"], **ctrl["models"]}.items():
            run = Path(item["run"])
            suite = read(run / "test_suite.json")
            require(
                item["seed"] == seed
                and suite["label_field"] == "text_label"
                and suite["split"] == "test"
                and suite["metric_protocol"] == VERSION
                and suite["source_sha256"] == hashes["test"]
                and file_hash(run / f"seed_{seed}_text_only_model.pth") == item["checkpoint"],
                run,
            )
            text.setdefault(name, {})[seed] = suite["clean"]
            costs.append(resources(run, name, seed))
            for k in ("clean", "noisy", "drop", "missing", "flip"):
                add(name, "all", k, suite["summary"][k])
        visual.setdefault("PhoBERT", {})[seed] = baseline(
            a.text_root / f"seed-{seed}", seed, gold, hashes
        )
        for name in names:
            run, seconds = locate(name, seed)
            costs.append(resources(run, name, seed, seconds))
            if name in encoders:
                record = baseline(run, seed, gold, hashes, encoders[name])
            else:
                meta, rows = validate_eval(run, hashes, seed)
                record = score(rows, gold)
                require(abs(record["f_score"] - meta["f_score"]) < 1e-8, run)
            visual.setdefault(name, {})[seed] = record
        full, seconds = locate("F5", seed)
        costs.append(resources(full, "F5", seed, seconds))
        receipt = read(a.paper / f"stress-{seed}.json")
        for k, sha in receipt["identity"].items():
            if k != "runner":
                require(file_hash(full / k) == sha, k)
        for support, stress in [("full", "none"), *stress_cases]:
            name = "F5" if (support, stress) == ("full", "none") else f"F5_{support}_{stress}"
            if name != "F5":
                stem = f"evaluation-{support}-{stress}"
                require(
                    receipt["results"][stem]
                    == [
                        file_hash(full / (stem + suffix))
                        for suffix in (".json", "-predictions.json")
                    ],
                    stem,
                )
            meta, rows = validate_eval(full, hashes, seed, support, stress)
            result = score(rows, gold)
            require(abs(result["f_score"] - meta["f_score"]) < 1e-8, name)
            visual.setdefault(name, {})[seed] = result
            if name == "F5":
                for aspect in ASPECTS:
                    pairs = [
                        (
                            r["text_predictions"][aspect] == r["truth"][aspect],
                            r["predictions"][aspect] == r["truth"][aspect],
                        )
                        for r in rows
                    ]
                    add(name, aspect, "helped", sum(not t and p for t, p in pairs))
                    add(name, aspect, "harmed", sum(t and not p for t, p in pairs))
        for group, comparisons in (
            (visual, [("F5", n) for n in visual if n != "F5"]),
            (
                text,
                [
                    ("clean_weighted", "C2"),
                    ("C3", "paired_ce"),
                    ("paired_ce", "C2"),
                    ("C3", "clean_weighted"),
                    ("C4", "C3"),
                ],
            ),
        ):
            for left, right in comparisons:
                x, y = group[left][seed], group[right][seed]
                key = f"{left} - {right}"
                metric = "F1_drop" if right.startswith("F5_") else "delta_F1"
                add(key, "all", metric, x["f_score"] - y["f_score"])
                for aspect in ASPECTS:
                    add(key, aspect, metric, x["aspects"][aspect][2] - y["aspects"][aspect][2])
    out = a.paper / ("extended_summary" if a.extended else "summary")
    out.mkdir(exist_ok=True)
    write_metrics(out / "text.csv", text, "text_label", seeds)
    write_metrics(out / "visual.csv", visual, TARGET, seeds)
    write_csv(out / "paired.csv", list(paired(differences, seeds)))
    selection = a.paper / "loss_selection.json"
    if selection.exists():
        write_csv(out / "loss_selection.csv", read(selection)["lock"]["runs"])
    fields = dict.fromkeys(k for row in costs for k in row)
    write_csv(out / "resources.csv", [dict(fields, **row) for row in costs])
