"""Load locked text-only/content2 runs and predict without target labels."""

import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from baseline_data import ASPECTS, POLARITIES
from fcmf_text import build_phobert_text, validate_checkpoint
from text_only import TextOnlyDataset, TextOnlyClassifier


def load_run(run_dir, device, model_path=None, vncorenlp_dir=None, cache_dir=None):
    root = Path(run_dir)
    cfg = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    multimodal = (root / "best_model.pth").is_file()
    path = (
        root / "best_model.pth" if multimodal else root / f"seed_{cfg['seed']}_text_only_model.pth"
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    saved = ckpt["contract"]["preprocessing"] if multimodal else ckpt["text_metadata"]
    model_path = model_path or cfg["pretrained_model"]
    tokenizer, preprocess, meta = build_phobert_text(
        model_path,
        vncorenlp_dir or cfg["vncorenlp_dir"],
        cache_dir or cfg["text_cache_dir"],
        root / "tokenizer",
        cfg["noise_normalization"],
        protect_unicode=saved.get("preprocessing", {}).get("segmentation_transport")
        == "protect-nonbmp-v1",
        normalization_profile=cfg.get("normalization_profile", "full"),
    )
    if multimodal:
        from TCVA_model import Content2Model

        contract = ckpt["contract"]
        meta["aspects"] = ASPECTS
        if meta != saved:
            raise ValueError("Content2 inference text identity mismatch")
        if cfg["variant"] != contract["variant"] or cfg["label_field"] != contract["label_field"]:
            raise ValueError("Content2 run configuration does not match checkpoint contract")
        cfg["_cnn_sha256"] = contract.get("cnn_sha256")
        feature_config = contract.get("linguistic_features")
        model = Content2Model(
            model_path,
            variant=cfg["variant"],
            visual_dropout=cfg["visual_dropout"],
            num_imgs=cfg["num_imgs"],
            num_rois=cfg["num_rois"],
            feature_config=feature_config,
            disable_aspect=cfg.get("disable_aspect", False),
            disable_reliability=cfg.get("disable_reliability", False),
            disable_modality_dropout=cfg.get("disable_modality_dropout", False),
            aspect_attention=contract.get("aspect_attention", False),
            disable_adaptive_fusion=contract.get("disable_adaptive_fusion", False),
            disable_image=contract.get("disable_image", False),
            disable_roi=contract.get("disable_roi", False),
        )
    else:
        feature_config = saved.get("linguistic_features")
        meta.update(
            format="phobert-text-only-v3" if feature_config else "phobert-text-only-v2",
            aspects=ASPECTS,
            polarities=POLARITIES,
            label_field=cfg["label_field"],
        )
        if feature_config:
            meta["linguistic_features"] = feature_config
        validate_checkpoint(ckpt, meta)
        model = TextOnlyClassifier(model_path, feature_config=feature_config)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return cfg, model, tokenizer, preprocess, feature_config, multimodal


def predict(
    run_dir, records, device="cpu", support="full", image_dir=None, roi_csv=None, **overrides
):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    cfg, model, tokenizer, preprocess, fc, multimodal = load_run(run_dir, device, **overrides)
    if not isinstance(records, list) or not records:
        raise ValueError("Expected nonempty record list")
    # Synthetic empty labels satisfy Dataset schema only; they are never used as truth.
    records = [{**r, "list_img": r.get("list_img", []), cfg["label_field"]: []} for r in records]
    outputs = []
    cnns = None
    with torch.no_grad():
        for record in records:
            visual = (
                multimodal
                and support != "no_visual"
                and bool(record["list_img"] or record.get("roi_files"))
            )
            if multimodal and cfg["variant"] in ("F0", "F1") and not visual:
                raise ValueError("F0/F1 have no text fallback; use a text-only run or F2-F5")
            if visual:
                from TCVA_data import Content2Dataset
                from phobert_resnet_runtime import features
                from run_TCVA import build_cnns

                if cnns is None:
                    cnns = build_cnns(device, pretrained=False)
                    from phobert_common.config import file_hash

                    if (
                        cfg.get("_cnn_sha256")
                        and file_hash(Path(run_dir) / "cnn_states.pth") != cfg["_cnn_sha256"]
                    ):
                        raise ValueError("CNN checkpoint fingerprint mismatch")
                    states = torch.load(
                        Path(run_dir) / "cnn_states.pth", map_location="cpu", weights_only=True
                    )
                    for net, state in zip(cnns, states):
                        net.load_state_dict(state, strict=True)
                        net.eval()
                data = Content2Dataset(
                    [record],
                    tokenizer,
                    preprocess,
                    image_dir or cfg["image_dir"],
                    roi_csv or Path(cfg["data_dir"]) / "roi_data.csv",
                    cfg["num_imgs"],
                    cfg["num_rois"],
                    cfg["label_field"],
                    fc,
                )
                batch = next(iter(DataLoader(data, batch_size=1)))
                encoded = list(features(batch[:8], *cnns, device))
                if len(batch) == 9:
                    encoded.append(batch[8].to(device))
            else:
                data = TextOnlyDataset(
                    [record], tokenizer, preprocess, cfg["label_field"], feature_config=fc
                )
                batch = next(iter(DataLoader(data, batch_size=1)))
                if multimodal:
                    n, r = cfg["num_imgs"], cfg["num_rois"]
                    encoded = [
                        torch.zeros(1, n, 49, 2048, device=device),
                        torch.zeros(1, n, r, 2048, device=device),
                        torch.zeros(1, n, r, 4, device=device),
                        batch["input_ids"].to(device),
                        torch.zeros_like(batch["input_ids"]).to(device),
                        batch["attention_mask"].to(device),
                        torch.ones(1, 6, 219, device=device),
                        torch.zeros(1, 6, dtype=torch.long, device=device),
                        torch.zeros(1, n, dtype=torch.bool, device=device),
                        torch.zeros(1, n, r, dtype=torch.bool, device=device),
                    ]
                    if fc:
                        encoded.append(batch["linguistic_features"].to(device))
            row = dict(comment=record["comment"], aspects={}, visual_support=visual)
            if multimodal:
                model.support = support if visual else "no_visual"
                logits = []
                diagnostics = []
                for aspect in range(6):
                    logit, d = model(encoded, aspect)
                    logits.append(logit[0])
                    diagnostics.append(d)
                probabilities = torch.stack(logits).softmax(-1).cpu()
            else:
                kwargs = (
                    {"linguistic_features": batch["linguistic_features"].to(device)} if fc else {}
                )
                probabilities = (
                    model(
                        batch["input_ids"].to(device), batch["attention_mask"].to(device), **kwargs
                    )[0]
                    .softmax(-1)
                    .cpu()
                )
                diagnostics = [None] * 6
            if not torch.isfinite(probabilities).all():
                raise RuntimeError("Nonfinite probabilities")
            for i, aspect in enumerate(ASPECTS):
                pred = int(probabilities[i].argmax())
                result = dict(
                    label=list(POLARITIES)[pred],
                    probabilities={p: float(probabilities[i, j]) for p, j in POLARITIES.items()},
                )
                d = diagnostics[i]
                if d is not None:
                    result["gates"] = d["gates"][0].cpu().tolist()
                row["aspects"][aspect] = result
            outputs.append(row)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input")
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--support", choices=["full", "no_image", "no_roi", "no_visual"], default="full")
    for key in ("image_dir", "roi_csv", "model_path", "vncorenlp_dir", "cache_dir"):
        p.add_argument("--" + key)
    args = p.parse_args()
    records = (
        [dict(comment=args.text)]
        if args.text is not None
        else json.loads(Path(args.input).read_text(encoding="utf-8"))
    )
    result = predict(
        args.run_dir,
        records,
        args.device,
        args.support,
        args.image_dir,
        args.roi_csv,
        model_path=args.model_path,
        vncorenlp_dir=args.vncorenlp_dir,
        cache_dir=args.cache_dir,
    )
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
