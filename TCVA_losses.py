"""Training-only loss policies; class weights are estimated from train labels only."""

import math
import torch
from torch.nn import functional as F
from baseline_data import ASPECTS


def loss_policy(train_audit, kind="ce", gamma=2.0):
    if (
        kind not in ("ce", "weighted_ce", "focal")
        or not math.isfinite(gamma)
        or gamma < 0
    ):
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
        weights.append([sum(values) / (present * n) if n else 0.0 for n in values])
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
    ce = F.cross_entropy(logits.float(), targets, reduction="none")
    if policy["kind"] == "weighted_ce":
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
