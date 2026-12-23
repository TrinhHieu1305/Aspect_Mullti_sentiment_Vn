"""Audit effective pairs using train only; optional surface-only diagnostic."""

import argparse
import json
from pathlib import Path
from phobert_common.config import file_hash
from phobert_common.preprocessing.augmentation import NoiseAugmenter
from phobert_common.preprocessing.normalization_v3 import (
    VietnameseNormalizerV3,
    clean_surface,
    safe_text,
)
from phobert_common.preprocessing.vietnamese import normalize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("train.json"))
    p.add_argument("--model", default="phobert-base-v2")
    p.add_argument("--vncorenlp", default="VnCoreNLP-master")
    p.add_argument("--cache", default="cache/consistency_audit")
    p.add_argument("--output", type=Path, default=Path("step1_pair_audit.json"))
    p.add_argument(
        "--surface_only",
        action="store_true",
        help="No JVM/tokenizer; does not prove token differences",
    )
    p.add_argument("--probability", type=float, default=0.5)
    p.add_argument("--severity", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epoch", type=int, default=0)
    args = p.parse_args()
    records = json.loads(args.train.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected nonempty train record list")
    normalizer = VietnameseNormalizerV3()
    preprocess = tokenizer = None
    if not args.surface_only:
        from fcmf_text import build_phobert_text

        tokenizer, preprocess, _ = build_phobert_text(
            args.model,
            args.vncorenlp,
            args.cache,
            noise_normalization="rules_v3",
            protect_unicode=True,
        )
    aug = NoiseAugmenter(("teencode",), args.probability, args.severity, args.seed)
    legacy_aug = NoiseAugmenter(
        ("teencode", "whitespace", "unicode"), args.probability, args.severity, args.seed
    )
    counts = dict(
        samples=len(records),
        legacy_raw_changed=0,
        legacy_remaining_after_normalization=0,
        new_source_changed=0,
        new_remaining_after_hygiene=0,
    )
    if tokenizer is not None:
        counts.update(effective_token_pairs=0, legacy_token_pairs=0)
    examples = []
    for index, record in enumerate(records):
        raw = safe_text(record["comment"])
        old = legacy_aug(raw, index, args.epoch)
        source = normalizer(normalize(raw))
        noisy = aug(source, index, args.epoch)
        surface = clean_surface(noisy)
        counts["legacy_raw_changed"] += raw != old
        counts["legacy_remaining_after_normalization"] += source != normalizer(normalize(old))
        counts["new_source_changed"] += source != noisy
        counts["new_remaining_after_hygiene"] += source != surface
        if tokenizer is not None:
            clean_tokens = [
                tokenizer(
                    f"{aspect} </s></s> {preprocess(raw)}",
                    max_length=170,
                    truncation=True,
                    padding="max_length",
                )["input_ids"]
                for aspect in ("location", "food", "room", "facilities", "service", "public area")
            ]
            noisy_tokens = [
                tokenizer(
                    f"{aspect} </s></s> {preprocess.segment_surface(noisy)}",
                    max_length=170,
                    truncation=True,
                    padding="max_length",
                )["input_ids"]
                for aspect in ("location", "food", "room", "facilities", "service", "public area")
            ]
            old_tokens = [
                tokenizer(
                    f"{aspect} </s></s> {preprocess(old)}",
                    max_length=170,
                    truncation=True,
                    padding="max_length",
                )["input_ids"]
                for aspect in ("location", "food", "room", "facilities", "service", "public area")
            ]
            counts["effective_token_pairs"] += clean_tokens != noisy_tokens
            counts["legacy_token_pairs"] += clean_tokens != old_tokens
        if source != surface and len(examples) < 10:
            examples.append(
                dict(sample_index=index, raw=raw, clean_surface=source, noisy_surface=surface)
            )
    report = dict(
        train_sha256=file_hash(args.train),
        seed=args.seed,
        epoch=args.epoch,
        mode="surface_only" if args.surface_only else "real_vncorenlp_and_tokenizer",
        normalization=normalizer.metadata,
        augmentation=aug.metadata,
        counts=counts,
        examples=examples,
        limitation="Surface differences alone do not prove token differences, gradients, or label preservation; manual sentiment checks remain necessary.",
    )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
