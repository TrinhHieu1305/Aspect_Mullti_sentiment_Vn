"""Training-only loss policies; class weights are estimated from train labels only."""

import math
from baseline_data import ASPECTS


WEIGHTED = ("weighted_ce", "sqrt_ce", "capped_ce")


def loss_policy(train_audit, kind="ce", gamma=2.0):
    if kind not in ("ce", *WEIGHTED, "focal") or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("Invalid sentiment loss policy")
    counts, weights = [], []
    for aspect in ASPECTS:
        values = [
            train_audit["class_counts"][aspect].get(
                str(i), train_audit["class_counts"][aspect].get(i, 0)
            )
            for i in range(4)
        ]
        present = sum(n > 0 for n in values)
        counts.append(values)
        # Absent classes have no training targets and receive weight zero.
        row = [sum(values) / (present * n) if n else 0.0 for n in values]
        if present and kind in ("sqrt_ce", "capped_ce"):
            # The mean inverse-frequency weight over training examples is one.
            row = [math.sqrt(w) if kind == "sqrt_ce" else min(w, 5.0) for w in row]
            scale = sum(values) / sum(w * n for w, n in zip(row, values))
            row = [w * scale for w in row]
        weights.append(row)
    return dict(
        version="aspect-loss-v1",
        kind=kind,
        gamma=gamma,
        train_counts=counts,
        class_weights=weights,
        reduction="sample_mean; weighted_ce uses fixed train-normalized weights",
        focal_alpha="none",
        evaluation_loss="unweighted_ce",
    )


def sentiment_loss(logits, targets, aspect, policy):
    import torch
    from torch.nn import functional as F

    ce = F.cross_entropy(logits.float(), targets, reduction="none")
    if policy["kind"] in WEIGHTED:
        weights = logits.new_tensor(
            policy["class_weights"][aspect], dtype=torch.float32
        )
        ce = ce * weights[targets]
    elif policy["kind"] == "focal":
        # At CE=0 the derivative of x**gamma is infinite for 0 < gamma < 1.
        # Keep the power finite even when the target probability rounds to one.
        error = (-torch.expm1(-ce)).clamp_min(torch.finfo(ce.dtype).tiny)
        ce = error.pow(policy["gamma"]) * ce
    return ce.mean()
