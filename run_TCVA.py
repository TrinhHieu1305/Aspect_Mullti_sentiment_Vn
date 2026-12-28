"""Train/evaluate F0-F5 with pure-text inputs and separate visual support."""

import argparse
import json
from pathlib import Path
import random
import math
import time
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from baseline_data import ASPECTS, audit, read_split, labels_for
from TCVA_model import Content2Model, transfer_text_checkpoint
from TCVA_fusion import VARIANTS, weak_relevance_loss
from research_protocol import VERSION as METRIC_VERSION
from TCVA_data import Content2Dataset
from TCVA_losses import loss_policy, sentiment_loss
from fcmf_text import build_phobert_text, save_text_bundle
from phobert_common.config import file_hash
from phobert_resnet_runtime import features
from research_reporting import metric_record
from results_reporting import BatchProgress, log_message, render_result, save_result
from training_steps import (
    optimizer_steps_per_epoch,
    accumulation_sample_weight,
    step_optimizer,
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_cnns(device, pretrained=True):
    from torchvision.models import resnet152, ResNet152_Weights
    from fcmf_framework.resnet_utils import myResNetImg, myResNetRoI

    weights = ResNet152_Weights.IMAGENET1K_V2 if pretrained else None
    image = myResNetImg(resnet152(weights=weights), False, device).to(device).eval()
    roi = myResNetRoI(resnet152(weights=weights), False, device).to(device).eval()
    for network in (image, roi):
        network.requires_grad_(False)
    return image, roi


def make_loader(cfg, split, tokenizer, preprocess, shuffle=False, stress="none", source=None):
    records = read_split(source or Path(cfg.data_dir) / f"{split}.json")
    normalized = None
    processed = getattr(cfg, "processed_data_dir", None)
    if processed and source is None:
        directory = Path(processed)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["splits"][split]
        if (
            manifest.get("version") != "content2-clean-v1"
            or entry["source_sha256"] != file_hash(Path(cfg.data_dir) / f"{split}.json")
            or entry["sha256"] != file_hash(directory / f"{split}.json")
            or manifest["normalization"] != preprocess.metadata.get("noise_normalization")
        ):
            raise ValueError("Processed data identity/normalization mismatch")
        exported = read_split(directory / f"{split}.json")
        if len(exported) != len(records) or entry["count"] != len(records):
            raise ValueError("Processed split size mismatch")
        for original, row in zip(records, exported):
            if {k: v for k, v in row.items() if k != "normalized_comment"} != original:
                raise ValueError("Processed split changed raw data or labels")
        normalized = [r["normalized_comment"] for r in exported]
    for record in records:
        labels_for(record, cfg.label_field)
    if stress == "shuffled":
        if len(records) < 2:
            raise ValueError("Need at least two records for shuffled visuals")
        records = [
            {
                **r,
                "list_img": records[(i + 1) % len(records)]["list_img"],
                "roi_files": records[(i + 1) % len(records)].get("roi_files", []),
            }
            for i, r in enumerate(records)
        ]
    data = Content2Dataset(
        records,
        tokenizer,
        preprocess,
        cfg.image_dir,
        Path(cfg.data_dir) / "roi_data.csv",
        cfg.num_imgs,
        cfg.num_rois,
        cfg.label_field,
        getattr(cfg, "feature_config", None),
        **({"normalized_texts": normalized} if normalized is not None else {}),
    )
    return DataLoader(
        data,
        batch_size=cfg.microbatch if shuffle else cfg.eval_batch_size,
        shuffle=shuffle,
    )


def encode_batch(batch, cnns, device):
    base = batch[:8] if len(batch) == 9 else batch
    encoded = list(features(base, *cnns, device))
    if len(batch) == 9:
        encoded.append(batch[8].to(device))
    return encoded


def evaluate(model, loader, cnns, device, stress="none", *, title="EVAL", root=None):
    model.eval()
    truth, predictions = ({a: [] for a in ASPECTS} for _ in range(2))
    rows, loss_sum, count = [], 0.0, 0
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad():
        progress = BatchProgress(loader, title, root)
        for batch in progress:
            previous_loss = loss_sum
            encoded = encode_batch(batch, cnns, device)
            if stress == "zero":
                encoded[0] = torch.zeros_like(encoded[0])
                encoded[1] = torch.zeros_like(encoded[1])
                # Keep availability true: a feature corruption test, not absence.
            b = encoded[7].shape[0]
            batch_rows = [
                dict(
                    sample_index=count + i,
                    truth={},
                    predictions={},
                    text_predictions={},
                    gates={},
                    relevance={},
                    support_ratio={},
                    availability={},
                )
                for i in range(b)
            ]
            for aspect, name in enumerate(ASPECTS):
                logits, diagnostics = model(encoded, aspect)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Nonfinite logits")
                labels = encoded[7][:, aspect]
                loss_sum += torch.nn.functional.cross_entropy(
                    logits, labels, reduction="sum"
                ).item()
                pred = logits.argmax(-1)
                truth[name].append(labels.cpu().numpy())
                predictions[name].append(pred.cpu().numpy())
                for i, row in enumerate(batch_rows):
                    row["truth"][name], row["predictions"][name] = (
                        labels[i].item(),
                        pred[i].item(),
                    )
                    if diagnostics is not None:
                        row["text_predictions"][name] = (
                            diagnostics["text_logits"][i].argmax().item()
                        )
                        row["availability"][name] = diagnostics["availability"][i].cpu().tolist()
                        row["gates"][name] = diagnostics["gates"][i].cpu().tolist()
                        row["support_ratio"][name] = (
                            diagnostics["support_norm"][i]
                            / diagnostics["text_norm"][i].clamp_min(1e-8)
                        ).item()
                        if diagnostics["relevance_logits"] is not None:
                            row["relevance"][name] = (
                                diagnostics["relevance_logits"][i].sigmoid().cpu().tolist()
                            )
            rows.extend(batch_rows)
            progress.update_loss((loss_sum - previous_loss) / b)
            count += b
    if device.type == "cuda":
        torch.cuda.synchronize()
    record = metric_record(truth, predictions)
    record.update(
        eval_loss=loss_sum / count,
        seconds=time.perf_counter() - start,
        peak_memory_mb=(
            torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0
        ),
        support=model.support,
        stress=stress,
    )
    return record, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "data_dir",
        "image_dir",
        "pretrained_model",
        "vncorenlp_dir",
        "text_checkpoint",
    ):
        parser.add_argument("--" + key)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--c4_lock", help="VN_SCL locked.json, selects C4 for --seed")
    parser.add_argument("--processed_data_dir")
    parser.add_argument("--aspect_attention", action="store_true")
    parser.add_argument("--disable_adaptive_fusion", action="store_true")
    parser.add_argument("--require_source_protocol", action="store_true")
    parser.add_argument("--cross_label_transfer", action="store_true")
    parser.add_argument("--sentiment_loss", choices=("ce", "weighted_ce", "focal"), default="ce")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--disable_image", action="store_true")
    parser.add_argument("--disable_roi", action="store_true")
    parser.add_argument(
        "--fp16", action="store_true", help="CUDA train AMP only; dev/test remain FP32"
    )
    for flag in ("disable_aspect", "disable_reliability", "disable_modality_dropout"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument(
        "--plain_text_control",
        action="store_true",
        help="F1 warm-start from supervised C1 text checkpoint, warmup-epoch-matched control",
    )
    parser.add_argument("--variant", choices=VARIANTS, default="F5")
    parser.add_argument(
        "--label_field", choices=["text_label", "text_img_label"], default="text_label"
    )
    parser.add_argument("--noise_normalization", choices=["off", "rules_v3"], default="rules_v3")
    parser.add_argument("--text_cache_dir", default="cache/content2")
    parser.add_argument("--num_imgs", type=int, default=7)
    parser.add_argument("--num_rois", type=int, default=4)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--visual_dropout", type=float, default=0.2)
    parser.add_argument("--relevance_weight", type=float, default=0.1)
    parser.add_argument("--text_loss_weight", type=float, default=0.0)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--test_file", help="Evaluation-only frozen robustness JSON")
    parser.add_argument("--evaluate_only", action="store_true")
    parser.add_argument(
        "--skip_test",
        action="store_true",
        help="Train and choose the epoch on dev only; score test later with --evaluate_only",
    )
    parser.add_argument(
        "--support", choices=["full", "no_image", "no_roi", "no_visual"], default="full"
    )
    parser.add_argument("--stress", choices=["none", "shuffled", "zero"], default="none")
    args = parser.parse_args()
    root = Path(args.output_dir).resolve()
    support, stress, cpu, test_file = (
        args.support,
        args.stress,
        args.no_cuda,
        args.test_file,
    )
    evaluating = args.evaluate_only
    if evaluating and args.skip_test:
        parser.error("--skip_test is training-only")
    if evaluating:
        args = argparse.Namespace(
            **json.loads((root / "run_config.json").read_text(encoding="utf-8"))
        )
    else:
        if args.c4_lock:
            from vnscl_metrics import locked_c4

            if args.text_checkpoint or args.plain_text_control:
                parser.error("--c4_lock replaces --text_checkpoint and requires enhanced C4")
            args.c4_lock = str(Path(args.c4_lock).resolve())
            args.text_checkpoint = str(locked_c4(args.c4_lock, args.seed)[0])
            args.require_source_protocol = True
        for key in ("data_dir", "image_dir", "pretrained_model", "vncorenlp_dir"):
            if not getattr(args, key):
                parser.error("--" + key + " is required for training")
        if args.variant != "F0" and not args.text_checkpoint:
            parser.error("F1-F5 require --text_checkpoint from content 1")
        if args.cross_label_transfer and (
            not args.text_checkpoint or args.label_field != "text_img_label"
        ):
            parser.error(
                "--cross_label_transfer requires --text_checkpoint and --label_field text_img_label"
            )
        if not math.isfinite(args.focal_gamma) or args.focal_gamma < 0:
            parser.error("--focal_gamma must be finite and nonnegative")
        if args.variant == "F0" and args.text_checkpoint:
            parser.error("F0 must start from pretrained PhoBERT, not enhanced checkpoint")
        if support != "full" or stress != "none" or test_file:
            parser.error("Support/stress flags are evaluation-only")
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(root)
    if (
        min(
            args.microbatch,
            args.accumulation,
            args.eval_batch_size,
            args.epochs,
            args.num_imgs,
            args.num_rois,
        )
        < 1
    ):
        parser.error("Sizes must be positive")
    if (
        any(
            not math.isfinite(v)
            for v in (
                args.visual_dropout,
                args.learning_rate,
                args.relevance_weight,
                args.text_loss_weight,
            )
        )
        or args.learning_rate <= 0
    ):
        parser.error("Finite learning rate and loss settings required")
    if not 0 <= args.visual_dropout <= 1 or args.relevance_weight < 0 or args.text_loss_weight < 0:
        parser.error("Invalid dropout/loss weights")
    if args.plain_text_control and args.variant != "F1":
        parser.error("Plain text control is only valid for F1")
    if args.variant in ("F0", "F1") and support != "full":
        parser.error("F0/F1 baseline has no residual fallback; use stress evaluation")
    for key in (
        "data_dir",
        "image_dir",
        "pretrained_model",
        "vncorenlp_dir",
        "text_cache_dir",
    ):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    if getattr(args, "processed_data_dir", None):
        args.processed_data_dir = str(Path(args.processed_data_dir).resolve())
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu" if cpu else "cuda")
    if getattr(args, "fp16", False) and device.type != "cuda":
        parser.error("--fp16 requires CUDA; CPU training uses FP32")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; explicit --no_cuda required for CPU smoke tests")
    root.mkdir(parents=True, exist_ok=True)
    saved_contract = (
        json.loads((root / "text_metadata.json").read_text(encoding="utf-8"))
        if evaluating
        else None
    )
    feature_config = saved_contract.get("linguistic_features") if evaluating else None
    source_meta = saved_contract["preprocessing"] if evaluating else {}
    if not evaluating and args.text_checkpoint:
        source_meta = torch.load(args.text_checkpoint, map_location="cpu", weights_only=True)[
            "text_metadata"
        ]
        feature_config = source_meta.get("linguistic_features")
    preprocessing = source_meta.get("preprocessing", {})
    protect_unicode = (
        preprocessing.get("segmentation_transport") == "protect-nonbmp-v1"
        if preprocessing
        else True
    )
    args.normalization_profile = preprocessing.get("noise_normalization", {}).get("profile", "full")
    tokenizer, preprocess, text_metadata = build_phobert_text(
        args.pretrained_model,
        args.vncorenlp_dir,
        args.text_cache_dir,
        tokenizer_path=root / "tokenizer" if evaluating else None,
        noise_normalization=args.noise_normalization,
        protect_unicode=protect_unicode,
        normalization_profile=args.normalization_profile,
    )
    text_metadata["aspects"] = ASPECTS
    data_audit = audit(args.data_dir, args.label_field)
    policy = loss_policy(
        data_audit["splits"]["train"],
        getattr(args, "sentiment_loss", "ce"),
        getattr(args, "focal_gamma", 2.0),
    )
    args.feature_config = feature_config
    feature_kwargs = {"feature_config": feature_config} if feature_config is not None else {}
    if getattr(args, "aspect_attention", False):
        feature_kwargs["aspect_attention"] = True
    if getattr(args, "disable_adaptive_fusion", False):
        feature_kwargs["disable_adaptive_fusion"] = True
    for flag in ("disable_image", "disable_roi"):
        if getattr(args, flag, False):
            feature_kwargs[flag] = True
    model = Content2Model(
        args.pretrained_model,
        args.variant,
        args.visual_dropout,
        num_imgs=args.num_imgs,
        num_rois=args.num_rois,
        disable_aspect=args.disable_aspect,
        disable_reliability=args.disable_reliability,
        disable_modality_dropout=args.disable_modality_dropout,
        **feature_kwargs,
    ).to(device)
    contract = dict(
        version="content2-v2",
        plain_text_control=args.plain_text_control,
        metric_protocol=METRIC_VERSION,
        cnn_policy="frozen-eval",
        linguistic_features=feature_config,
        variant=args.variant,
        label_field=args.label_field,
        num_imgs=args.num_imgs,
        num_rois=args.num_rois,
        visual_dropout=args.visual_dropout,
        preprocessing=text_metadata,
        visual_ratio=0.5,
        visual_text_aux=False,
        disable_aspect=args.disable_aspect,
        disable_reliability=args.disable_reliability,
        disable_modality_dropout=args.disable_modality_dropout,
    )
    if any(
        getattr(args, k, False)
        for k in (
            "aspect_attention",
            "disable_adaptive_fusion",
            "disable_image",
            "disable_roi",
        )
    ):
        contract.update(
            version="content2-v3",
            aspect_attention=getattr(args, "aspect_attention", False),
            disable_adaptive_fusion=getattr(args, "disable_adaptive_fusion", False),
            disable_image=getattr(args, "disable_image", False),
            disable_roi=getattr(args, "disable_roi", False),
        )
    # Old CE checkpoints predate both the CLI option and the objective metadata.
    if not evaluating or hasattr(args, "sentiment_loss") or "sentiment_objective" in saved_contract:
        contract["sentiment_objective"] = policy
        contract["cross_label_transfer"] = getattr(args, "cross_label_transfer", False)
    source = None
    if getattr(args, "fp16", False):
        contract.update(training_precision="cuda-amp-fp16", evaluation_precision="fp32")
    if not evaluating and args.text_checkpoint:
        source = transfer_text_checkpoint(
            model,
            args.text_checkpoint,
            text_metadata,
            args.label_field,
            expected_train_sha=data_audit["splits"]["train"]["sha256"],
            plain_control=args.plain_text_control,
            cross_label_transfer=args.cross_label_transfer,
            c4_lock=args.c4_lock,
            expected_seed=args.seed,
            **(
                {
                    "expected_protocol": METRIC_VERSION,
                    "expected_data_fingerprints": {
                        k: v["sha256"] for k, v in data_audit["splits"].items()
                    },
                }
                if getattr(args, "require_source_protocol", False)
                else {}
            ),
        )
    cnns = build_cnns(device, pretrained=not evaluating)
    if evaluating:
        if file_hash(root / "cnn_states.pth") != saved_contract.get("cnn_sha256"):
            raise ValueError("CNN checkpoint fingerprint mismatch")
        contract["cnn_sha256"] = saved_contract["cnn_sha256"]
    checkpoint_path = root / "best_model.pth"
    log_message(root, f"TCVA {args.variant} | seed {args.seed} | {args.label_field} | "
                      f"Text checkpoint = {args.text_checkpoint or 'none'}")
    if not evaluating:
        save_text_bundle(root, tokenizer, contract, args)
        write_json(root / "data_audit.json", data_audit)
        write_json(root / "text_transfer.json", source)
        torch.save([net.state_dict() for net in cnns], root / "cnn_states.pth")
        contract["cnn_sha256"] = file_hash(root / "cnn_states.pth")
        write_json(root / "text_metadata.json", contract)
        train = make_loader(args, "train", tokenizer, preprocess, True)
        dev = make_loader(args, "dev", tokenizer, preprocess)
        groups = [
            {
                "params": [
                    p
                    for n, p in model.named_parameters()
                    if ("bias" in n or "LayerNorm.weight" in n) == no_decay
                ],
                "weight_decay": 0.0 if no_decay else 0.01,
            }
            for no_decay in (False, True)
        ]
        optimizer = torch.optim.AdamW(groups, lr=args.learning_rate)
        scaler = torch.cuda.amp.GradScaler() if getattr(args, "fp16", False) else None
        steps = optimizer_steps_per_epoch(len(train), args.accumulation) * args.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
        best = -1.0
        best_epoch = None
        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            donors = {}
            total = count = 0
            rel_sum = 0.0
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            progress = BatchProgress(train, f"TRAIN epoch {epoch} of {args.epochs} (zero-based)", root)
            for step, batch in enumerate(progress):
                previous_loss = total
                encoded = encode_batch(batch, cnns, device)
                weight, update = accumulation_sample_weight(
                    step,
                    len(train),
                    args.accumulation,
                    len(train.dataset),
                    train.batch_size,
                )
                for aspect in range(6):
                    context = (
                        torch.autocast(device_type="cuda", dtype=torch.float16)
                        if scaler is not None
                        else nullcontext()
                    )
                    with context:
                        logits, diag = model(encoded, aspect)
                        targets = encoded[7][:, aspect]
                        loss = sentiment_loss(logits, targets, aspect, policy)
                        if diag is not None:
                            loss = loss + args.text_loss_weight * sentiment_loss(
                                diag["text_logits"], targets, aspect, policy
                            )
                            donor = donors.get(aspect)
                            if donor is not None and donor["image"].shape[0] != logits.shape[0]:
                                donor = None
                            rel, donor = weak_relevance_loss(model.fusion, diag, donor)
                            donors[aspect] = donor
                            loss = loss + args.relevance_weight * rel
                            rel_sum += rel.detach().item() * logits.shape[0]
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    total += loss.detach().item() * logits.shape[0]
                    if scaler is not None:
                        scaler.scale(loss * weight).backward()
                    else:
                        (loss * weight).backward()
                progress.update_loss((total - previous_loss) / encoded[7].shape[0])
                count += encoded[7].shape[0]
                if update:
                    step_optimizer(
                        optimizer,
                        scheduler,
                        model.parameters(),
                        torch.nn.utils.clip_grad_norm_,
                        scaler=scaler,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0
            record, rows = evaluate(model, dev, cnns, device, title="DEV", root=root)
            record.update(
                train_seconds=train_seconds,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                peak_train_memory_mb=peak,
                relevance_train_loss=rel_sum / count,
            )
            improved = record["f_score"] >= best
            if improved:
                best_epoch = epoch
            save_result(root, dict(split="dev", epoch=epoch, train_loss=total / count,
                                   best_epoch=best_epoch, best_f1=max(best, record["f_score"]), **record))
            if improved:
                best = record["f_score"]
                torch.save(
                    dict(
                        model_state_dict=model.state_dict(),
                        contract=contract,
                        epoch=epoch,
                        data_audit=data_audit,
                        text_source=source,
                    ),
                    checkpoint_path,
                )
                write_json(root / "dev_predictions.json", rows)
        if args.skip_test:
            log_message(root, f"Best dev epoch = {best_epoch} | F1 = {best:.6f} | Test not scored")
            return
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["contract"] != contract or checkpoint["data_audit"] != data_audit:
        raise ValueError("Checkpoint configuration/preprocessing/data mismatch")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    states = torch.load(root / "cnn_states.pth", map_location="cpu", weights_only=True)
    for network, state in zip(cnns, states):
        network.load_state_dict(state, strict=True)
        network.eval()
    model.support = support
    test = make_loader(args, "test", tokenizer, preprocess, stress=stress, source=test_file)
    record, rows = evaluate(model, test, cnns, device, stress, title="TEST", root=root)
    source_hash = file_hash(test_file or Path(args.data_dir) / "test.json")
    record["source_sha256"] = source_hash
    record["clean_source_sha256"] = data_audit["splits"]["test"]["sha256"]
    name = f"evaluation-{support}-{stress}" + ("-" + source_hash[:8] if test_file else "")
    result = dict(
        split="test",
        epoch=checkpoint["epoch"],
        checkpoint_selection="best_dev",
        variant=args.variant,
        label_field=args.label_field,
        **record,
    )
    write_json(root / (name + ".json"), result)
    write_json(root / (name + "-predictions.json"), rows)
    result["checkpoint"] = str(checkpoint_path)
    if support == "full" and stress == "none" and not test_file:
        save_result(root, result)
    else:
        log_message(root, name + "\n" + render_result(result))


if __name__ == "__main__":
    main()
