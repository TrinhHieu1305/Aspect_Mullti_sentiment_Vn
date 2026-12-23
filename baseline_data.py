"""Validate text-only targets without importing neural or visual libraries."""

import json
from pathlib import Path
from collections import Counter
from phobert_common.config import file_hash

ASPECTS = ["Location", "Food", "Room", "Facilities", "Service", "Public_area"]
POLARITIES = {"None": 0, "Negative": 1, "Neutral": 2, "Positive": 3}


def labels_for(record, label_field="text_label"):
    if label_field not in ("text_label", "text_img_label"):
        raise ValueError("Unsupported label field")
    entries = record[label_field]
    if not isinstance(entries, list):
        raise ValueError(f"{label_field} must be a list; empty list means all None")
    labels, seen = dict.fromkeys(ASPECTS, 0), set()
    for entry in entries:
        if not isinstance(entry, str) or entry.count("#") != 1:
            raise ValueError(f"Invalid label: {entry!r}")
        aspect, polarity = entry.split("#")
        if aspect not in labels or polarity not in POLARITIES or aspect in seen:
            raise ValueError(f"Invalid or duplicate aspect label: {entry}")
        seen.add(aspect)
        labels[aspect] = POLARITIES[polarity]
    return [labels[a] for a in ASPECTS]


def read_split(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected nonempty record list: {path}")
    return records


def audit(data_dir, label_field="text_label", splits=("train", "dev", "test")):
    result = dict(label_field=label_field, empty_label_policy="all six aspects None", splits={})
    for split in splits:
        path = Path(data_dir) / f"{split}.json"
        records = read_split(path)
        from phobert_common.preprocessing.normalization_v3 import safe_text

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"{split}[{index}] must be an object")
            try:
                safe_text(record["comment"])
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{split}[{index}] has invalid/missing comment") from exc
        labels = [labels_for(r, label_field) for r in records]
        result["splits"][split] = dict(
            count=len(records),
            sha256=file_hash(path),
            empty_labels=sum(not r[label_field] for r in records),
            class_counts={
                a: dict(Counter(row[i] for row in labels)) for i, a in enumerate(ASPECTS)
            },
        )
    return result
