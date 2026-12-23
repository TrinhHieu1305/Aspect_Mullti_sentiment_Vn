"""Dry-run by default. Gate the full matrix on pretrained smoke and inference."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sweep_control import ROOT, read
from scripts.tcva_compare import MODELS, LOSSES, compare


def call(script, *args):
    subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--images", type=Path, default=ROOT / "image/image")
    p.add_argument("--model", type=Path, default=ROOT / "phobert-base-v2")
    p.add_argument("--vncorenlp", type=Path, default=ROOT / "VnCoreNLP-master")
    p.add_argument(
        "--official",
        type=Path,
        default=ROOT / "output/content1_official_20261203_100937",
    )
    p.add_argument(
        "--processed", type=Path, default=ROOT / "output/content2_clean_20261204"
    )
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    assets = [
        "--data_dir",
        a.data.resolve(),
        "--image_dir",
        a.images.resolve(),
        "--model",
        a.model.resolve(),
        "--vncorenlp",
        a.vncorenlp.resolve(),
    ]
    if a.execute:
        call("research_preflight.py", *assets, "--output", root / "preflight.json")
    for smoke in (True, False):
        dest = root / ("smoke" if smoke else "official")
        args = [
            *assets,
            "--content1_root",
            a.official.resolve(),
            "--processed_data_dir",
            a.processed.resolve(),
            "--output_root",
            dest,
            "--models",
            *MODELS,
            "--cross_label_transfer",
            "--label_field",
            "text_img_label",
        ]
        if smoke:
            args.extend(["--seeds", 0, "--epochs", 1, "--stage", "train"])
        else:
            args.extend(
                [
                    "--seeds",
                    0,
                    1,
                    2,
                    "--epochs",
                    8,
                    "--losses",
                    *LOSSES,
                    "--focal_gamma",
                    2,
                ]
            )
        if a.execute:
            args.append("--execute")
        call("run_two_contents.py", *args)
        tasks = read(
            dest / ("pipeline_status-train.json" if smoke else "pipeline_status.json")
        )["tasks"]
        if [sum(t["stage"] == s for t in tasks) for s in ("train", "evaluate")] != (
            [2, 0] if smoke else [18, 360]
        ):
            raise ValueError("Unexpected TCVA matrix")
        if not a.execute:
            continue
        if any(t["status"] != "complete" for t in tasks):
            raise ValueError("Incomplete experiment")
        compare(dest, smoke)
        if smoke:
            sample = next(r for r in read(a.data / "test.json") if r.get("list_img"))
            source = dest / "inference_input.json"
            source.write_text(json.dumps([sample]), encoding="utf-8")
            for name in MODELS:
                output = dest / (name + "_inference.json")
                call(
                    "research_inference.py",
                    "--run_dir",
                    dest / "content2" / name / "seed-0",
                    "--input",
                    source,
                    "--output",
                    output,
                    "--device",
                    "cuda",
                )
                if len(read(output)[0]["aspects"]) != 6:
                    raise ValueError(output)


if __name__ == "__main__":
    main()
