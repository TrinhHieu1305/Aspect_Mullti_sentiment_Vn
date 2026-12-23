"""Train-only review sheets; gold labels must be supplied by human reviewers."""

import argparse
import csv
import json
from pathlib import Path
import random
from phobert_common.config import digest, file_hash
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, safe_text
from phobert_common.preprocessing.vietnamese import normalize


def prepare(train, output, count=200, seed=17):
    if count < 2:
        raise ValueError("At least two review samples required")
    records = json.loads(Path(train).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Expected JSON records")
    groups = {}
    normalizer = VietnameseNormalizerV3()
    for index, row in enumerate(records):
        raw = safe_text(row["comment"])
        if not raw:
            continue
        identity = digest(normalize(raw))
        groups.setdefault(
            identity,
            dict(
                sample_id=identity,
                source_index=index,
                raw=raw,
                candidate=normalizer(normalize(raw)),
            ),
        )
    changed = [r for r in groups.values() if r["raw"] != r["candidate"]]
    unchanged = [r for r in groups.values() if r["raw"] == r["candidate"]]
    rng = random.Random(seed)
    rng.shuffle(changed)
    rng.shuffle(unchanged)
    selected = changed[: count // 2] + unchanged[: count - count // 2]
    remaining = [
        r for r in changed[count // 2 :] + unchanged[count - count // 2 :] if r not in selected
    ]
    selected += remaining[: max(0, count - len(selected))]
    rng.shuffle(selected)
    # Unique normalized raw-text groups are assigned to exactly one partition.
    for index, row in enumerate(selected):
        row["partition"] = "heldout" if index % 2 else "development"
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        version="normalization-review-v1",
        train_sha256=file_hash(train),
        seed=seed,
        normalization=normalizer.metadata,
        count=len(selected),
        samples=selected,
        warning="Sampled for review, not population prevalence. No machine output is gold.",
    )
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [
        "sample_id",
        "source_index",
        "partition",
        "raw",
        "candidate",
        "gold_text",
        "needs_correction",
        "preserves_sentiment",
        "reviewer",
        "notes",
    ]
    with (root / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                **r,
                "gold_text": "",
                "needs_correction": "",
                "preserves_sentiment": "",
                "reviewer": "",
                "notes": "",
            }
            for r in selected
        )
    return manifest


def score(manifest_path, review_path, partition="heldout", require_complete=False):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = {r["sample_id"]: r for r in manifest["samples"]}
    with Path(review_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    completed = []
    pending = 0
    uncertain = 0
    for row in rows:
        key = row["sample_id"]
        if key not in expected or key in seen:
            raise ValueError("Unknown or duplicate review sample")
        seen.add(key)
        source = expected[key]
        for field in ("raw", "candidate", "partition", "source_index"):
            if row[field] != str(source[field]):
                raise ValueError("Source fields modified: " + field)
        if row["partition"] != partition:
            continue
        if any(
            not row[k].strip()
            for k in ("gold_text", "needs_correction", "preserves_sentiment", "reviewer")
        ):
            pending += 1
            continue
        if row["needs_correction"] not in ("yes", "no", "uncertain") or row[
            "preserves_sentiment"
        ] not in ("yes", "no", "uncertain"):
            raise ValueError("Annotations must be yes/no/uncertain")
        if row["needs_correction"] == "no" and row["gold_text"] != row["raw"]:
            raise ValueError("needs_correction=no requires gold_text equal to raw")
        if row["needs_correction"] == "yes" and row["gold_text"] == row["raw"]:
            raise ValueError("needs_correction=yes requires a corrected gold_text")
        uncertain += (
            row["needs_correction"] == "uncertain" or row["preserves_sentiment"] == "uncertain"
        )
        completed.append(row)
    if seen != set(expected):
        raise ValueError("Review sheet missing source samples")
    if require_complete and pending:
        raise ValueError("Review still has pending gold annotations")

    def ratio(n, d):
        return n / d if d else None

    corrected = [
        r for r in completed if r["needs_correction"] != "uncertain" and r["candidate"] != r["raw"]
    ]
    needed = [r for r in completed if r["needs_correction"] == "yes"]
    clean = [r for r in completed if r["needs_correction"] == "no"]
    sentiment = [r for r in completed if r["preserves_sentiment"] != "uncertain"]
    return dict(
        partition=partition,
        annotated=len(completed),
        pending=pending,
        uncertain=uncertain,
        status="human_annotations_scored" if completed else "awaiting_human_annotation",
        exact_correction_precision=ratio(
            sum(r["candidate"] == r["gold_text"] for r in corrected), len(corrected)
        ),
        exact_correction_recall=ratio(
            sum(r["candidate"] == r["gold_text"] for r in needed), len(needed)
        ),
        clean_text_damage_rate=ratio(sum(r["candidate"] != r["raw"] for r in clean), len(clean)),
        sentiment_preservation_rate=ratio(
            sum(r["preserves_sentiment"] == "yes" for r in sentiment), len(sentiment)
        ),
        note="Exact-match canonical gold metric; alternate valid wordings need adjudication. Uncertain answers excluded from corresponding rate.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--train", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--seed", type=int, default=17)
    p = sub.add_parser("score")
    p.add_argument("--manifest", required=True)
    p.add_argument("--review", required=True)
    p.add_argument("--partition", choices=["development", "heldout"], default="heldout")
    p.add_argument("--output", required=True)
    p.add_argument("--require_complete", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.train, args.output, args.count, args.seed)
        print("Prepared", result["count"], "unannotated train samples")
    else:
        result = score(args.manifest, args.review, args.partition, args.require_complete)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
