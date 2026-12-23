#!/usr/bin/env python3
"""Check the ViMACSA files expected by the training and evaluation scripts."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--verify-images", action="store_true", help="Decode every referenced image before training")
    args = parser.parse_args()

    required = [
        "train.json", "dev.json", "test.json", "roi_data.csv",
        "resnet152_image_label.json", "resnet152_roi_label.json",
    ]
    missing = [name for name in required if not (args.data_dir / name).is_file()]
    if missing:
        raise SystemExit("Missing required dataset files: " + ", ".join(missing))
    if not args.image_dir.is_dir():
        raise SystemExit(f"Image directory not found: {args.image_dir}")

    with (args.data_dir / "resnet152_image_label.json").open(encoding="utf-8") as f:
        image_labels = json.load(f)
    with (args.data_dir / "resnet152_roi_label.json").open(encoding="utf-8") as f:
        roi_labels = json.load(f)
    roi = pd.read_csv(args.data_dir / "roi_data.csv")
    if "file_name" not in roi.columns:
        raise SystemExit("roi_data.csv must contain a file_name column")

    all_missing, counts = [], {}
    referenced = set()
    for split in ("train", "dev", "test"):
        frame = pd.read_json(args.data_dir / f"{split}.json")
        absent = {"comment", "list_img", "text_img_label"} - set(frame.columns)
        if absent:
            raise SystemExit(f"{split}.json is missing columns: {sorted(absent)}")
        counts[split] = len(frame)
        for names in frame["list_img"]:
            for name in names:
                path = args.image_dir / name
                referenced.add(path)
                if not path.is_file():
                    all_missing.append(str(path))
    print(f"Split sizes: {counts}")
    print(f"Image aspect labels: {len(image_labels)}; RoI aspect labels: {len(roi_labels)}")
    print(f"RoI rows: {len(roi)}")
    if all_missing:
        sample = "\n".join(all_missing[:20])
        raise SystemExit(f"Missing {len(all_missing)} referenced images. First missing files:\n{sample}")
    print(f"Unique referenced images: {len(referenced)}")
    if args.verify_images:
        from PIL import Image
        broken = []
        for path in sorted(referenced):
            try:
                with Image.open(path) as img:
                    img.convert('RGB').load()
            except Exception as exc:
                broken.append(f"{path}: {exc}")
        if broken:
            raise SystemExit(f"Unreadable images: {len(broken)}\n" + '\n'.join(broken[:20]))
        print("All referenced images decoded successfully.")
    print("Dataset file and image checks passed.")


if __name__ == "__main__":
    main()
