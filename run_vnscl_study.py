"""Five-seed replication and post-25/12 development study."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from baseline_data import ASPECTS
from phobert_common.config import file_hash
from run_vnscl_c0_c4 import (
    Experiment,
    SEEDS,
    averages,
    check_pair,
    eligible,
    fixed_configs,
    summarize,
    write_csv,
)
from vnscl_audit import verify
from vnscl_metrics import read, save


def screen(base, evaluate, out):
    def stage(name, options, valid, target):
        rows = [dict(config=c, metrics=evaluate(c)) for c in options]
        candidates = [r for r in rows if valid(r["metrics"])]
        winner = max(candidates, key=lambda r: r["metrics"][target], default=None)
        save(out / (name + ".json"), dict(screening=rows, selected=winner))
        if not winner:
            raise ValueError(f"No eligible {name} candidate. Test remains locked.")
        return winner["config"]

    ref = evaluate(base)
    losses = [base] + [
        dict(base, sentiment_loss=k) for k in ("ce", "sqrt_ce", "capped_ce")
    ]
    losses.extend(dict(base, sentiment_loss="focal", focal_gamma=g) for g in (1.0, 2.0))
    c3 = stage(
        "neutral",
        losses,
        lambda m: all(m[k] >= ref[k] - 0.005 for k in ("score", "negative")),
        "neutral",
    )
    control = evaluate(c3)
    valid = lambda m: eligible(m, control)
    best = stage(
        "lambda",
        [
            dict(
                c3,
                consistency_weight=w,
                consistency_temperature=1.0,
                consistency_warmup_epochs=0,
            )
            for w in (1.5, 2.0, 2.5, 3.0)
        ],
        valid,
        "score",
    )
    c4 = stage(
        "temperature",
        [
            dict(best, consistency_temperature=t, consistency_warmup_epochs=n)
            for t in (1.0, 1.5, 2.0)
            for n in (0, 1)
        ],
        valid,
        "score",
    )
    return dict(C3=c3, C4=c4)


def select(experiments, base, out):
    def evaluate(cfg):
        rows = []
        for exp in experiments[:3]:
            run, metrics = exp.train(cfg)
            detail = read(run / "dev_suite.json")["clean"]["class_details"]
            rows.append(
                dict(
                    metrics,
                    negative=mean(detail[a]["f1"][1] for a in ASPECTS),
                    neutral=mean(detail[a]["f1"][2] for a in ASPECTS),
                )
            )
        return averages(rows)

    return screen(base, evaluate, out)


def paired(rows, models):
    index = {(r["model"], r["seed"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {(m, s) for m in models for s in SEEDS}:
        raise ValueError("Missing, duplicate or unexpected model/seed")
    pairs = []
    for left, right in (("C4", "C3"), ("C4", "C0"), ("C3", "C0")):
        if right not in models:
            continue
        for metric in rows[0]:
            if metric in ("model", "seed"):
                continue
            if any(index[m, s][metric] is None for m in (left, right) for s in SEEDS):
                continue
            ds = [index[left, s][metric] - index[right, s][metric] for s in SEEDS]
            avg = mean(ds)
            half = 2.776445105 * stdev(ds) / len(ds) ** 0.5  # t(.975, df=4)
            direction = -1 if metric.startswith(("drop", "missing", "flip")) else 1
            pairs.append(
                dict(
                    pair=left + "-" + right,
                    metric=metric,
                    mean=avg,
                    std=stdev(ds),
                    low=avg - half,
                    high=avg + half,
                    wins=sum(d * direction > 0 for d in ds),
                    **{f"seed_{s}": d for s, d in enumerate(ds)},
                )
            )
    return pairs


def report(out, rows, configs, label):
    pairs = paired(rows, configs)
    rows.sort(key=lambda r: (r["model"], r["seed"]))
    summarize(out, rows, SEEDS)
    write_csv(out / "paired.csv", pairs)
    lines = [
        "# VN_SCL " + label,
        "",
        "Five seeds, mean ± sample SD. All values in percentage points.",
        "",
        "|Metric|" + "|".join(sorted(configs)) + "|",
        "|---|" + "---|" * len(configs),
    ]
    for key in rows[0]:
        if key in ("model", "seed"):
            continue
        cells = []
        for model in sorted(configs):
            values = [r[key] for r in rows if r["model"] == model]
            cells.append(
                "NA"
                if None in values
                else f"{100*mean(values):.3f} ± {100*stdev(values):.3f}"
            )
        lines.append("|" + key + "|" + "|".join(cells) + "|")
    lines.extend(
        [
            "",
            "Paired t intervals over seeds only, unadjusted for multiple comparisons.",
            "Primary comparisons use score for consistency and clean Neutral F1 for loss.",
            "",
            "|Pair|Metric|Delta|95% CI|Wins|",
            "|---|---|---|---|---|",
        ]
    )
    for r in pairs:
        lines.append(
            "|{pair}|{metric}|{:.3f}|[{:.3f}, {:.3f}]|{wins}/5|".format(
                100 * r["mean"], 100 * r["low"], 100 * r["high"], **r
            )
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def aggregate(paths, data, out, configs, label):
    rows = []
    for seed, path in enumerate(paths):
        actual, result = verify(path, data, out / f"audit-{seed}")
        if actual != configs or any(r["seed"] != seed for r in result):
            raise ValueError(f"Configuration or seed mismatch at {seed}")
        rows.extend(result)
    report(out, rows, configs, label)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["audit", "original", "improved", "report", "all"])
    p.add_argument("--fixed_config_from", type=Path, required=True)
    p.add_argument("--output_root", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, default=Path("."))
    p.add_argument("--model", type=Path)
    p.add_argument("--vncorenlp", type=Path)
    args = p.parse_args()
    root = args.output_root.resolve()
    source = args.fixed_config_from.resolve()
    if root.is_relative_to(source.parent):
        p.error("Use a separate output tree")
    root.mkdir(parents=True, exist_ok=True)
    base = fixed_configs(
        source, {k: file_hash(args.data_dir / (k + ".json")) for k in ("train", "dev")}
    )
    if args.stage == "audit":
        try:
            verify(source, args.data_dir, root / "historical")
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        return
    if args.stage != "report":
        if not args.model or not args.vncorenlp:
            p.error("Training requires --model and --vncorenlp")
        from research_preflight import preflight

        status = preflight(
            args.data_dir,
            None,
            args.model,
            args.vncorenlp,
            text_only=True,
            dev_only=True,
        )
        save(root / "preflight.json", status)
        if status["errors"]:
            p.error(" | ".join(status["errors"]))
    results = {}
    for phase in ("original", "improved"):
        if args.stage not in (phase, "all", "report"):
            continue
        out = root / phase
        out.mkdir(exist_ok=True)
        paths = [out / f"seed-{s}" / "vnscl" / "locked.json" for s in SEEDS]
        selection = out / "selection.json"
        if args.stage != "report":
            reuse = False
            if phase == "original" and not paths[1].parent.exists():
                try:
                    old, _ = verify(source, args.data_dir, root / "historical")
                    reuse = (
                        old == base and read(source)["lock"]["experiment"]["seed"] == 1
                    )
                except (ValueError, OSError, KeyError) as exc:
                    print("Retrain seed 1:", exc, flush=True)
            experiments = []
            for s in SEEDS:
                if reuse and s == 1:
                    continue
                exp = Experiment(
                    argparse.Namespace(**{**vars(args), "seed": s, "output_root": out})
                )
                exp.suite("dev")
                experiments.append(exp)
            if selection.exists():
                prior = read(selection)
                if prior["source"] != file_hash(source) or prior["reuse"] != reuse:
                    raise ValueError("Changed historical source or reuse policy")
                configs = prior["configs"]
            else:
                configs = (
                    base
                    if phase == "original"
                    else select(experiments, base["C3"], out)
                )
                check_pair(configs)
                save(
                    selection,
                    dict(configs=configs, source=file_hash(source), reuse=reuse),
                )
            for exp in experiments:
                exp.freeze(configs)
            for exp in experiments:
                exp.test()
        chosen = read(selection)
        if chosen["source"] != file_hash(source):
            raise ValueError("Changed source lock")
        if phase == "original" and chosen["configs"] != base:
            raise ValueError("Original configuration differs from source")
        if phase == "improved" and (
            chosen["reuse"] or set(chosen["configs"]) != {"C3", "C4"}
        ):
            raise ValueError("Expected a separate improved C3/C4 study")
        if chosen["reuse"]:
            paths[1] = source
        results[phase] = aggregate(
            paths,
            args.data_dir,
            out,
            chosen["configs"],
            (
                "original fixed configuration"
                if phase == "original"
                else "post-25/12 exploratory"
            ),
        )
    if len(results) == 2:
        for model in ("C3", "C4"):
            comparison = [
                dict(r, model=alias)
                for phase, alias in (("original", "C3"), ("improved", "C4"))
                for r in results[phase]
                if r["model"] == model
            ]
            deltas = paired(comparison, ("C3", "C4"))
            for row in deltas:
                row["pair"] = model + " improved-original"
            write_csv(root / f"{model}_improvement.csv", deltas)


if __name__ == "__main__":
    main()
