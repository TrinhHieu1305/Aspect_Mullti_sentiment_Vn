"""Build word counts for the robust_v2 and robust_v3 profiles from train.json only."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phobert_common.config import file_hash
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, safe_text
from phobert_common.preprocessing.restoration import DEFAULTS, RESOURCE, VERSION, fit
from phobert_common.preprocessing.vietnamese import normalize, robust_rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "train.json")
    parser.add_argument("--output", type=Path, default=RESOURCE)
    args = parser.parse_args()
    rules = robust_rules(VietnameseNormalizerV3())
    records = json.loads(args.train.read_text(encoding="utf-8"))
    unigrams, bigrams = fit(rules(normalize(safe_text(r["comment"]))) for r in records)
    table = {}
    for (left, right), count in sorted(bigrams.items()):
        table.setdefault(left, {})[right] = count
    data = dict(
        version=VERSION,
        train_sha256=file_hash(args.train),
        options=DEFAULTS,
        unigrams=dict(sorted(unigrams.items())),
        bigrams=table,
    )
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"))
    print(args.output, len(unigrams), "words", len(bigrams), "pairs")


if __name__ == "__main__":
    main()
