"""Train/evaluate PhoBERT without loading images, RoIs or visual category files."""

import argparse
import json
import random
import time
import math
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from fcmf_text import build_phobert_text, save_text_bundle, validate_checkpoint
from noise_reporting import noise_mask, noise_metrics
from research_reporting import metric_record, write_predictions
from results_reporting import BatchProgress, log_message, render_robustness, save_result
from text_only import ASPECTS, POLARITIES, TextOnlyDataset, TextOnlyClassifier, read_split
from training_steps import accumulation_sample_weight, optimizer_steps_per_epoch, step_optimizer
from research_protocol import VERSION as METRIC_VERSION
from phobert_common.config import file_hash


def view_logits(model, batch, device, noisy=False):
    prefix = "noisy_" if noisy else ""
    kwargs = {}
    if prefix + "linguistic_features" in batch:
        kwargs["linguistic_features"] = batch[prefix + "linguistic_features"].to(device)
    return model(
        batch[prefix + "input_ids"].to(device),
        batch[prefix + "attention_mask"].to(device),
        **kwargs,
    )


def evaluate(model, loader, device, raw, mode, *, title="EVAL", root=None):
    model.eval()
    truth, predictions = ({a: [] for a in ASPECTS} for _ in range(2))
    total, count = 0.0, 0
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    evaluation_start = time.perf_counter()
    with torch.no_grad():
        progress = BatchProgress(loader, title, root)
        for batch in progress:
            previous_loss = total
            labels = batch["labels"].to(device)
            logits = view_logits(model, batch, device)
            total += torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), reduction="sum"
            ).item()
            progress.update_loss((total - previous_loss) / labels.shape[0])
            count += labels.numel()
            for i, a in enumerate(ASPECTS):
                truth[a].append(labels[:, i].cpu().numpy())
                predictions[a].append(logits[:, i].argmax(-1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - evaluation_start
    record = metric_record(truth, predictions)
    record.update(
        seconds=seconds,
        evaluation_samples_per_second=(count / len(ASPECTS)) / max(seconds, 1e-9),
        peak_memory_mb=torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0,
    )
    record.update(
        eval_loss=total / count,
        noise_subset=noise_metrics(
            noise_mask([r["comment"] for r in raw], mode),
            truth,
            predictions,
            mode,
            fixed_labels=True,
        ),
    )
    return record, truth, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data_dir", "pretrained_model", "vncorenlp_dir", "output_dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--eval_file",
        help="Evaluation-only frozen noisy JSON; does not replace original split fingerprints",
    )
    parser.add_argument("--text_cache_dir", default="cache/text_only")
    parser.add_argument("--noise_normalization", choices=["off", "rules_v3"], default="off")
    parser.add_argument(
        "--normalization_profile",
        choices=["full", "conservative", "extended", "robust_v2", "robust_v3"],
        default="full",
    )
    parser.add_argument("--feature_residual_limit", type=float, default=0.5)
    parser.add_argument("--zero_init_feature_residual", action="store_true")
    parser.add_argument("--clean_ce_weight", type=float, default=0.5)
    parser.add_argument("--sentiment_loss", choices=("ce", "weighted_ce", "sqrt_ce", "capped_ce", "focal"), default="ce")
    parser.add_argument("--focal_gamma", type=float, choices=(1.0, 2.0), default=2.0)
    parser.add_argument("--consistency_warmup_epochs", type=int, default=0)
    parser.add_argument("--guard_pairs", action="store_true")
    parser.add_argument(
        "--dev_only", action="store_true", help="Never open test data during selection"
    )
    parser.add_argument(
        "--score_suite", help="Evaluate a frozen benchmark using the selected checkpoint"
    )
    parser.add_argument("--selection_lock", help="Locked dev selection for held-out scoring")
    parser.add_argument(
        "--label_field", choices=["text_label", "text_img_label"], default="text_label"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--linguistic_features", action="store_true")
    parser.add_argument(
        "--feature_groups",
        nargs="+",
        choices=["negation", "intensity", "emoji", "punctuation", "surface", "length"],
        default=["negation", "intensity", "emoji", "punctuation", "surface", "length"],
    )
    parser.add_argument("--consistency_learning", action="store_true")
    parser.add_argument(
        "--pair_strategy",
        choices=["raw_normalized", "normalized_surface"],
        default="normalized_surface",
    )
    parser.add_argument("--empty_pair_policy", choices=["error", "warn"], default="error")
    parser.add_argument("--min_effective_pair_ratio", type=float, default=0.0)
    parser.add_argument("--consistency_weight", type=float, default=1.0)
    parser.add_argument("--consistency_temperature", type=float, default=1.0)
    parser.add_argument("--noise_probability", type=float, default=0.5)
    parser.add_argument("--noise_severity", type=float, default=0.3)
    parser.add_argument(
        "--noise_kinds",
        nargs="+",
        choices=["diacritics", "typo", "teencode", "whitespace", "unicode"],
        default=["teencode"],
    )
    parser.add_argument("--train_batch_size", type=int, default=8, help="Effective review batch")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--warmup_proportion", type=float, default=0.1)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument(
        "--do_eval", action="store_true", help="Evaluate locked best-dev checkpoint on test"
    )
    args = parser.parse_args()
    if args.score_suite:
        args.score_suite = str(Path(args.score_suite).resolve())
        if args.eval_file or (not args.dev_only and args.do_train):
            parser.error("Suite scoring during training requires dev_only and no eval_file")
    if args.dev_only and (args.do_eval or args.eval_file):
        parser.error("dev_only cannot evaluate test data")
    if not 0 <= args.clean_ce_weight <= 1 or not 0 <= args.feature_residual_limit <= 1:
        parser.error("Invalid CE weight or feature limit")
    if args.consistency_warmup_epochs < 0:
        parser.error("Invalid consistency warmup")
    args.metric_protocol = METRIC_VERSION
    args.objective_version = "clean-noisy-js-v3" if args.consistency_learning else "clean-ce-v1"
    if args.consistency_learning and (
        args.guard_pairs or args.clean_ce_weight != 0.5 or args.consistency_warmup_epochs
    ):
        args.objective_version = "clean-noisy-js-v4"
    args.optimization_protocol = "sample-weighted-accumulation-v1"
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.eval_file and args.do_train:
        parser.error("--eval_file is evaluation-only")
    if not (args.do_train or args.do_eval):
        parser.error("Specify --do_train and/or --do_eval")
    if (
        not math.isfinite(args.consistency_weight)
        or args.consistency_weight < 0
        or not math.isfinite(args.consistency_temperature)
        or args.consistency_temperature <= 0
    ):
        parser.error("Invalid consistency weight/temperature")
    if not 0 <= args.min_effective_pair_ratio <= 1:
        parser.error("min_effective_pair_ratio must be in [0,1]")
    from phobert_common.preprocessing.augmentation import NoiseAugmenter

    augmenter = (
        NoiseAugmenter(
            args.noise_kinds,
            args.noise_probability,
            args.noise_severity,
            args.seed,
            guard=args.guard_pairs,
        )
        if args.consistency_learning
        else None
    )
    if (
        min(
            args.train_batch_size,
            args.eval_batch_size,
            args.gradient_accumulation_steps,
            args.num_train_epochs,
        )
        < 1
        or args.train_batch_size % args.gradient_accumulation_steps
    ):
        parser.error("Positive sizes required; effective batch must divide by accumulation steps")
    for key in ("data_dir", "pretrained_model", "vncorenlp_dir", "output_dir", "text_cache_dir"):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    if (
        not 0 <= args.warmup_proportion <= 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error("Invalid learning rate or warmup proportion")
    root = Path(args.output_dir)
    if args.do_train and root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {root}")
    if not args.do_train and not args.dev_only and (root / "run_config.json").is_file():
        config = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
        if config.get("dev_only"):
            from vnscl_metrics import verify_selection

            if not args.selection_lock or not args.score_suite:
                parser.error(
                    "A dev-only checkpoint requires a selection lock and frozen test suite"
                )
            verify_selection(Path(args.selection_lock), root, args.seed, config)
    from baseline_data import audit

    data_audit = (
        audit(args.data_dir, args.label_field, ("train", "dev"))
        if args.dev_only
        else audit(args.data_dir, args.label_field)
    )
    args.augmentation = augmenter.metadata if augmenter else None
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    if device.type != "cuda" and not args.no_cuda:
        raise RuntimeError("CUDA unavailable; pass --no_cuda explicitly for CPU checks")
    root.mkdir(parents=True, exist_ok=True)
    protect_unicode = True
    if not args.do_train:
        saved_metadata = json.loads((root / "text_metadata.json").read_text(encoding="utf-8"))
        args.normalization_profile = (
            saved_metadata.get("preprocessing", {})
            .get("noise_normalization", {})
            .get("profile", "full")
        )
        protect_unicode = (
            saved_metadata.get("preprocessing", {}).get("segmentation_transport")
            == "protect-nonbmp-v1"
        )
    tokenizer, preprocess, metadata = build_phobert_text(
        args.pretrained_model,
        args.vncorenlp_dir,
        args.text_cache_dir,
        None if args.do_train else root / "tokenizer",
        args.noise_normalization,
        protect_unicode=protect_unicode,
        normalization_profile=args.normalization_profile,
    )
    metadata.update(
        format="phobert-text-only-v2",
        aspects=ASPECTS,
        polarities=POLARITIES,
        label_field=args.label_field,
    )
    feature_config = None
    if args.do_train and args.linguistic_features:
        from linguistic_features import fit_config

        feature_config = fit_config(
            [r["comment"] for r in read_split(Path(args.data_dir) / "train.json")],
            args.feature_groups,
        )
        if args.feature_residual_limit != 0.5 or args.zero_init_feature_residual:
            feature_config.update(
                residual_limit=args.feature_residual_limit,
                zero_init=args.zero_init_feature_residual,
            )
    elif not args.do_train:
        feature_config = saved_metadata.get("linguistic_features")
    if feature_config is not None:
        metadata.update(format="phobert-text-only-v3", linguistic_features=feature_config)
        model = TextOnlyClassifier(args.pretrained_model, feature_config=feature_config).to(device)
    else:
        model = TextOnlyClassifier(args.pretrained_model).to(device)
    checkpoint_path = root / f"seed_{args.seed}_text_only_model.pth"
    log_message(root, f"VN_SCL | seed {args.seed} | {args.label_field} | {root}")

    def loader(split, shuffle=False, source=None):
        raw = read_split(source or Path(args.data_dir) / f"{split}.json")
        data = TextOnlyDataset(
            raw,
            tokenizer,
            preprocess,
            args.label_field,
            augmenter=augmenter if shuffle else None,
            pair_strategy=args.pair_strategy,
            feature_config=feature_config,
        )
        return raw, DataLoader(
            data,
            shuffle=shuffle,
            batch_size=(
                args.train_batch_size // args.gradient_accumulation_steps
                if shuffle
                else args.eval_batch_size
            ),
        )

    if args.do_train:
        from consistency_learning import aspect_ce, clean_noisy_loss, consistency_weight_at_step

        class_weights = None
        focal_gamma = 0.0
        if args.sentiment_loss != "ce":
            from TCVA_losses import loss_policy

            args.sentiment_objective = loss_policy(
                data_audit["splits"]["train"], args.sentiment_loss, args.focal_gamma
            )
        if args.sentiment_loss == "focal":
            focal_gamma = args.sentiment_objective["gamma"]
            args.objective_version += "-focal-v1"
        elif args.sentiment_loss != "ce":
            args.objective_version += "-weighted-v1"
            class_weights = torch.tensor(
                args.sentiment_objective["class_weights"], device=device, dtype=torch.float32
            )
        save_text_bundle(root, tokenizer, metadata, args)
        if feature_config is not None:
            (root / "linguistic_features.json").write_text(
                json.dumps(feature_config, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        (root / "data_audit.json").write_text(json.dumps(data_audit, indent=2), encoding="utf-8")
        _, train = loader("train", True)
        dev_raw, dev = loader("dev")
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
        steps = (
            optimizer_steps_per_epoch(len(train), args.gradient_accumulation_steps)
            * args.num_train_epochs
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(steps * args.warmup_proportion), steps
        )
        best = -1.0
        best_epoch = None
        completed_steps = 0
        warmup_steps = args.consistency_warmup_epochs * (steps // args.num_train_epochs)
        for epoch in range(args.num_train_epochs):
            train.dataset.set_epoch(epoch)
            start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            model.train()
            optimizer.zero_grad()
            total, count = 0.0, 0
            component_sums = dict(classification=0.0, consistency=0.0, clean_ce=0.0, noisy_ce=0.0)
            pair_counts = dict(
                raw_changed=0, processed_changed=0, token_changed=0, feature_changed=0, pair_mask=0
            )
            if args.guard_pairs:
                pair_counts.update(rejected_cues=0, rejected_length=0)
            by_kind = {}
            progress = BatchProgress(train, f"TRAIN epoch {epoch} of {args.num_train_epochs} (zero-based)", root)
            for step, batch in enumerate(progress):
                labels = batch["labels"].to(device)
                logits = view_logits(model, batch, device)
                if not args.consistency_learning:
                    if class_weights is None and not focal_gamma:
                        loss = torch.nn.functional.cross_entropy(
                            logits.flatten(0, 1), labels.flatten()
                        ) * len(ASPECTS)
                    else:
                        loss = aspect_ce(logits, labels, class_weights, focal_gamma).sum(1).mean()
                else:
                    # Reuse clean output for a batch with no effective token changes.
                    noisy_logits = (
                        view_logits(model, batch, device, noisy=True)
                        if batch["pair_mask"].any()
                        else logits
                    )
                    loss, components = clean_noisy_loss(
                        logits,
                        noisy_logits,
                        labels,
                        batch["pair_mask"].to(device),
                        consistency_weight_at_step(
                            args.consistency_weight, completed_steps, warmup_steps
                        ),
                        args.consistency_temperature,
                        args.clean_ce_weight,
                        class_weights=class_weights,
                        focal_gamma=focal_gamma,
                    )
                    for key, value in components.items():
                        component_sums[key] += value.detach().item() * labels.shape[0]
                    for key in pair_counts:
                        pair_counts[key] += batch[key].sum().item()
                    for i, kind in enumerate(batch["noise_kind"]):
                        counts = by_kind.setdefault(
                            kind, dict(samples=0, **dict.fromkeys(pair_counts, 0))
                        )
                        counts["samples"] += 1
                        for key in pair_counts:
                            counts[key] += int(batch[key][i])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                batch_loss = loss.item()
                progress.update_loss(batch_loss)
                total += batch_loss * labels.shape[0]
                count += labels.shape[0]
                sample_weight, update = accumulation_sample_weight(
                    step,
                    len(train),
                    args.gradient_accumulation_steps,
                    len(train.dataset),
                    train.batch_size,
                )
                (loss * sample_weight).backward()
                if update:
                    completed_steps += 1
                    step_optimizer(
                        optimizer, scheduler, model.parameters(), torch.nn.utils.clip_grad_norm_
                    )
            if args.consistency_learning:
                from consistency_learning import validate_pair_counts

                problem = validate_pair_counts(pair_counts, count, args.min_effective_pair_ratio)
                if problem and args.empty_pair_policy == "error":
                    raise RuntimeError(problem)
                if problem:
                    warnings.warn(problem, RuntimeWarning)
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds = time.perf_counter() - start
            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0
            )
            dev_start = time.perf_counter()
            record, truth, predictions = evaluate(
                model, dev, device, dev_raw, args.noise_normalization, title="DEV", root=root
            )
            # Same summed-aspect loss scale as FCMF.
            record["eval_loss"] *= len(ASPECTS)
            record.update(
                train_seconds=train_seconds,
                dev_seconds=time.perf_counter() - dev_start,
                peak_train_memory_mb=peak_memory,
                samples_per_second=count / max(train_seconds, 1e-9),
            )
            if args.consistency_learning:
                record["training_objective"] = dict(
                    version=args.objective_version,
                    pair_strategy=args.pair_strategy,
                    weight=args.consistency_weight,
                    clean_ce_weight=args.clean_ce_weight,
                    warmup_steps=warmup_steps,
                    reduction="sum-aspects-mean-reviews; masked JS averaged over all reviews",
                    temperature=args.consistency_temperature,
                    **{key: value / count for key, value in component_sums.items()},
                )
                for counts in by_kind.values():
                    counts["effective_ratio"] = counts["pair_mask"] / counts["samples"]
                record["noise_pair_counts"] = dict(
                    by_kind=by_kind,
                    samples=count,
                    effective_ratio=pair_counts["pair_mask"] / count,
                    **pair_counts,
                )
                log_message(root, "Clean/noisy pairs: " + json.dumps(record["noise_pair_counts"]))
            improved = record["f_score"] >= best
            if improved:
                best_epoch = epoch
            save_result(root, dict(split="dev", epoch=epoch, train_loss=total / count,
                                   best_epoch=best_epoch, best_f1=max(best, record["f_score"]), **record))
            if improved:
                best = record["f_score"]
                torch.save(
                    dict(
                        epoch=epoch,
                        model_state_dict=model.state_dict(),
                        text_metadata=metadata,
                        training_config=vars(args),
                        metric_protocol=METRIC_VERSION,
                        consistency_evidence=record.get("noise_pair_counts"),
                        training_objective=record.get("training_objective"),
                        data_fingerprints={k: v["sha256"] for k, v in data_audit["splits"].items()},
                    ),
                    checkpoint_path,
                )
                write_predictions(root, "dev", truth, predictions)
    if args.do_eval or args.score_suite:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("metric_protocol") != METRIC_VERSION:
            raise ValueError("Checkpoint selected under a different/unknown metric protocol")
        validate_checkpoint(checkpoint, metadata)
        expected_hashes = {k: v["sha256"] for k, v in data_audit["splits"].items()}
        if checkpoint.get("training_config", {}).get("dev_only"):
            if not args.dev_only and not args.selection_lock:
                raise ValueError("Selection lock missing")
            expected_hashes.pop("test", None)
        if checkpoint.get("data_fingerprints") != expected_hashes:
            raise ValueError("Dataset fingerprints differ from the training run")
        model.load_state_dict(checkpoint["model_state_dict"])
        if args.score_suite:
            from vnscl_metrics import score_suite

            split = "dev" if args.dev_only else "test"

            def predict(source):
                raw, batches = loader(split, source=source)
                return evaluate(model, batches, device, raw, args.noise_normalization,
                                title=f"{split.upper()} {Path(source).stem}", root=root)

            suite = score_suite(
                root,
                Path(args.score_suite),
                Path(args.data_dir),
                split,
                predict,
                checkpoint["epoch"],
                args.label_field,
            )
            if split == "test":
                save_result(root, dict(suite["clean"], split=split, epoch=checkpoint["epoch"],
                                       checkpoint=str(checkpoint_path), label_field=args.label_field,
                                       robustness=suite["summary"]))
            else:
                log_message(root, render_robustness(suite["summary"]))
            return
        raw, test = loader("test", source=args.eval_file)
        record, truth, predictions = evaluate(model, test, device, raw, args.noise_normalization,
                                             title="TEST", root=root)
        record["eval_loss"] *= len(ASPECTS)
        source_hash = file_hash(args.eval_file or Path(args.data_dir) / "test.json")
        record.update(
            label_field=args.label_field,
            source_sha256=source_hash,
            clean_source_sha256=data_audit["splits"]["test"]["sha256"],
        )
        test_record = dict(
            split="test", epoch=checkpoint["epoch"], checkpoint_selection="best_dev", **record
        )
        if args.eval_file:
            name = "test-noisy-" + source_hash[:12]
            (root / (name + ".json")).write_text(
                json.dumps(test_record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            write_predictions(root, name, truth, predictions)
        else:
            save_result(root, dict(test_record, checkpoint=str(checkpoint_path)))
            write_predictions(root, "test", truth, predictions)


if __name__ == "__main__":
    main()
