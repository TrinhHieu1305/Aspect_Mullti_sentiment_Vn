"""Export clean text, preserving raw cues, labels and split identities."""

import argparse
import json
from pathlib import Path
from baseline_data import audit, read_split
from phobert_common.config import file_hash
from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, safe_text
from phobert_common.preprocessing.vietnamese import normalize


def prepare(data_dir, output):
    source, target = Path(data_dir), Path(output)
    identity = audit(source)
    normalizer = VietnameseNormalizerV3()
    splits = {s: read_split(source / f"{s}.json") for s in ("train", "dev", "test")}
    target.mkdir(parents=True, exist_ok=False)
    manifest = dict(version="content2-clean-v1", normalization=normalizer.metadata, splits={})
    for split, rows in splits.items():
        exported = [
            {**r, "normalized_comment": normalizer(normalize(safe_text(r["comment"])))}
            for r in rows
        ]
        path = target / f"{split}.json"
        path.write_text(json.dumps(exported, ensure_ascii=False), encoding="utf-8")
        manifest["splits"][split] = dict(
            source_sha256=identity["splits"][split]["sha256"],
            sha256=file_hash(path),
            count=len(rows),
        )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.data_dir, a.output_dir), indent=2))
