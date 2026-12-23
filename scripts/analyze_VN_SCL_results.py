"""Audit and analyze existing C0-C4 artifacts without loading models or training."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, output):
    output.mkdir(parents=True, exist_ok=False)
    suite = root / "robustness_suite"
    manifest = read(suite / "manifest.json")
    cases = {c["sha256"]: c for c in manifest["cases"] if c["kind"] != "clean"}
    assert len(cases) == 15, "Expected five noise kinds at three severity levels"
    for case in cases.values():
        assert sha(suite / case["file"]) == case["sha256"], "Modified frozen case"
    state = read(root / "pipeline_status.json")
    failed = [t["id"] for t in state["tasks"] if t["status"] != "complete"]
    rows, runs, class_rows, inventory = [], {}, [], []
    for run in sorted((root / "content1").glob("C*/seed-*")):
        config = read(run / "run_config.json")
        model, seed = run.parent.name, config["seed"]
        assert (model, seed) not in runs, "Duplicate run"
        runs[model, seed] = config
        audit = read(run / "data_audit.json")
        assert audit["splits"]["test"]["sha256"] == manifest["source_sha256"]
        clean = read(run / "test_results.json")
        files = [run / "test_results.json"] + sorted(run.glob("test-noisy-*.json"))
        assert len(files) == 16, f"Incomplete evaluations: {run}"
        seen = set()
        for path in files:
            d = read(path)
            assert d["metric_protocol"] == "vi-sentiment-fixed4-v1"
            assert d["label_field"] == "text_label"
            assert d["checkpoint_selection"] == "best_dev"
            assert d["epoch"] == clean["epoch"], "Different checkpoint epoch"
            assert d["clean_source_sha256"] == manifest["source_sha256"]
            case = (dict(kind="clean", severity=0.0) if path.name == "test_results.json"
                    else cases[d["source_sha256"]])
            key = case["kind"], case["severity"]
            assert key not in seen, "Duplicate condition"
            seen.add(key)
            assert abs(mean(v[2] for v in d["aspects"].values()) - d["f_score"]) < 1e-12
            for aspect, detail in d["class_details"].items():
                cm = detail["confusion_matrix"]
                values = []
                for i in range(4):
                    support = sum(cm[i])
                    predicted = sum(row[i] for row in cm)
                    f1 = 2 * cm[i][i] / (support + predicted) if support + predicted else 0.0
                    values.append(f1)
                    class_rows.append(dict(model=model, seed=seed, kind=key[0], severity=key[1],
                                           aspect=aspect, label=i, support=support, f1=f1))
                assert abs(mean(values) - d["aspects"][aspect][2]) < 1e-12
                assert sum(map(sum, cm)) == audit["splits"]["test"]["count"]
            for aspect in ["ALL"] + list(d["aspects"]):
                value = d["f_score"] if aspect == "ALL" else d["aspects"][aspect][2]
                original = clean["f_score"] if aspect == "ALL" else clean["aspects"][aspect][2]
                rows.append(dict(model=model, seed=seed, kind=key[0], severity=key[1], aspect=aspect,
                                 f1=value, clean_f1=original, drop=original-value,
                                 best_epoch_zero_based=d["epoch"]))
            inventory.append(dict(file=str(path.relative_to(root)), sha256=sha(path)))
    models = sorted({m for m, _ in runs})
    assert len(models) == 5 and len(runs) == 15
    shared = ["label_field", "learning_rate", "num_train_epochs", "train_batch_size",
              "gradient_accumulation_steps", "eval_batch_size", "warmup_proportion",
              "noise_kinds", "noise_probability", "noise_severity", "pair_strategy",
              "metric_protocol", "optimization_protocol"]
    reference = next(iter(runs.values()))
    for config in runs.values():
        assert all(config.get(k) == reference.get(k) for k in shared), "Uncontrolled training config"
    grouped = defaultdict(list)
    lookup = {}
    for row in rows:
        grouped[row["model"], row["kind"], row["severity"], row["aspect"]].append(row)
        lookup[row["model"], row["seed"], row["kind"], row["severity"], row["aspect"]] = row
    aggregate = []
    for (model, kind, severity, aspect), group in sorted(grouped.items()):
        assert sorted(r["seed"] for r in group) == [0, 1, 2]
        values = [r["f1"] for r in group]
        aggregate.append(dict(model=model, kind=kind, severity=severity, aspect=aspect,
                              seeds=3, mean_f1=mean(values), sample_std_f1=stdev(values),
                              min_f1=min(values), max_f1=max(values),
                              mean_drop=mean(r["drop"] for r in group)))
    deltas = []
    pairs = list(zip(models[:-1], models[1:])) + [(models[0], models[-1])]
    for before, after in pairs:
        for row in aggregate:
            if row["model"] != after:
                continue
            differences = [lookup[after, seed, row["kind"], row["severity"], row["aspect"]]["f1"]
                           - lookup[before, seed, row["kind"], row["severity"], row["aspect"]]["f1"]
                           for seed in [0, 1, 2]]
            deltas.append(dict(comparison=after[:2]+"-"+before[:2], kind=row["kind"],
                               severity=row["severity"], aspect=row["aspect"],
                               mean_delta=mean(differences), sample_std_delta=stdev(differences),
                               positive_seeds=sum(v > 1e-12 for v in differences),
                               seed0_delta=differences[0], seed1_delta=differences[1],
                               seed2_delta=differences[2]))
    write_csv(output / "per_seed_aspect.csv", rows)
    write_csv(output / "aggregate.csv", aggregate)
    write_csv(output / "paired_ablation.csv", deltas)
    write_csv(output / "class_details.csv", class_rows)
    write_csv(output / "noise_coverage.csv", list(cases.values()))
    result = dict(source_root=str(root.resolve()),
                  metric_protocol="vi-sentiment-fixed4-v1", run_count=len(runs),
                  evaluation_count=len(inventory), incomplete_tasks=failed,
                  sample_standard_deviation="ddof=1 across three training seeds",
                  validation="Frozen case hashes, split identity, metric, checkpoint epoch, confusion-matrix F1 and shared hyperparameters checked",
                  caveats=["Three seeds; descriptive deltas are not significance tests",
                           "Single frozen perturbation realization per condition; no estimate over noise-generation seeds",
                           "Test results must not be used to select hyperparameters or best seed",
                           "Conclusions apply only to the source_root recorded here"],
                  aggregate=aggregate, paired_ablation=deltas, inventory=inventory)
    (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    # Scientific figure: error bars are sample SD across seeds, not confidence intervals.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
    for ax, kind in zip(axes, sorted({c["kind"] for c in cases.values()})):
        for model in models:
            points = sorted([r for r in aggregate if r["model"] == model and r["aspect"] == "ALL"
                             and r["kind"] == kind], key=lambda r: r["severity"])
            ax.errorbar([p["severity"] for p in points], [100*p["mean_f1"] for p in points],
                        yerr=[100*p["sample_std_f1"] for p in points], marker="o", capsize=2, label=model[:2])
        ax.set_title(kind)
        ax.set_xlabel("Severity")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Macro-F1 (%) / sample SD")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(output / "noise_curves.png", dpi=180)
    plt.close(fig)
    print("SOURCE", root)
    print("CLEAN: model mean sample_sd per_seed")
    for model in models:
        row = next(r for r in aggregate if r["model"] == model and r["kind"] == "clean" and r["aspect"] == "ALL")
        print(model, round(100*row["mean_f1"], 4), round(100*row["sample_std_f1"],4),
              [round(100*lookup[model,s,"clean",0.0,"ALL"]["f1"],4) for s in [0,1,2]])
    print("NOISE: kind severity C0 C1 C2 C3 C4 delta_C4_C0_pp wins")
    for kind, severity in sorted({(c["kind"],c["severity"]) for c in cases.values()}):
        values = [next(r for r in aggregate if r["model"] == m and r["kind"] == kind and r["severity"] == severity and r["aspect"] == "ALL")["mean_f1"] for m in models]
        d = next(d for d in deltas if d["comparison"] == "C4-C0" and d["kind"] == kind and d["severity"] == severity and d["aspect"] == "ALL")
        print(kind,severity,*[round(100*v,3) for v in values],round(100*d["mean_delta"],3),d["positive_seeds"])
    print("CLEAN ASPECT C0 C4 delta_pp sd_C4")
    for aspect in sorted({r["aspect"] for r in rows}-{ "ALL" }):
        a,b=[next(r for r in aggregate if r["model"]==m and r["kind"]=="clean" and r["aspect"]==aspect) for m in [models[0],models[-1]]]
        print(aspect,round(a["mean_f1"]*100,3),round(b["mean_f1"]*100,3),round((b["mean_f1"]-a["mean_f1"])*100,3),round(b["sample_std_f1"]*100,3))
    print("OUTPUT",output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    analyze(args.root, args.output)
