"""Supervised paired views with symmetric Jensen-Shannon consistency."""

import math
import torch
from torch.nn import functional as F


def validate_pair_counts(counts, samples, minimum_ratio=0.0):
    if samples < 1 or counts["pair_mask"] == 0:
        return "No effective clean-noisy token pairs this epoch; consistency cannot learn. Check pair_strategy, normalization and noise settings."
    if counts["pair_mask"] / samples < minimum_ratio:
        return (
            f"Effective pair ratio {counts['pair_mask']/samples:.4f} is below {minimum_ratio:.4f}"
        )
    return None


def consistency_weight_at_step(weight, completed_steps, warmup_steps):
    if warmup_steps <= 1:
        return weight
    return weight * min(1.0, completed_steps / (warmup_steps - 1))


def aspect_ce(logits, labels, class_weights=None, focal_gamma=0.0):
    """Per-review, per-aspect CE, with fixed train weights (no batch renormalization)."""
    ce = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none").view_as(
        labels
    )
    if focal_gamma:
        ce = ce * (-torch.expm1(-ce)).pow(focal_gamma)
    if class_weights is None:
        return ce
    if class_weights.shape != logits.shape[1:]:
        raise ValueError("Expected class weights of shape [aspects, classes]")
    return ce * class_weights.gather(1, labels.T).T


def clean_noisy_loss(
    clean_logits,
    noisy_logits,
    labels,
    pair_mask,
    weight=1.0,
    temperature=1.0,
    clean_ce_weight=0.5,
    class_weights=None,
    focal_gamma=0.0,
):
    """Logits [B,A,C], labels [B,A], mask [B]; summed-aspect loss scale.

    Both views receive gradients. Identical token/feature inputs use clean CE only.
    The mask encodes eligibility, not a proof of semantic equivalence.
    JS is summed over eligible aspects and averaged over all reviews, so its
    weight is invariant to microbatch partitioning (including empty pairs).
    """
    if (
        weight < 0
        or not math.isfinite(weight)
        or temperature <= 0
        or not math.isfinite(temperature)
    ):
        raise ValueError("Finite nonnegative weight and positive temperature required")
    if clean_logits.shape != noisy_logits.shape or clean_logits.ndim != 3:
        raise ValueError("Paired logits must have identical [B,A,C] shape")
    b, a, _ = clean_logits.shape
    if labels.shape != (b, a) or pair_mask.shape != (b,):
        raise ValueError("Invalid labels or pair mask shape")
    clean_ce = aspect_ce(clean_logits, labels, class_weights, focal_gamma)
    noisy_ce = aspect_ce(noisy_logits, labels, class_weights, focal_gamma)
    mask = pair_mask.bool()[:, None].expand(b, a)
    if not 0 <= clean_ce_weight <= 1:
        raise ValueError("clean_ce_weight must be in [0, 1]")
    paired = clean_ce_weight * clean_ce + (1 - clean_ce_weight) * noisy_ce
    classification = torch.where(mask, paired, clean_ce).mean() * a
    log_p = F.log_softmax(clean_logits.float() / temperature, -1)
    log_q = F.log_softmax(noisy_logits.float() / temperature, -1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    js = 0.5 * ((log_p.exp() * (log_p - log_m)).sum(-1) + (log_q.exp() * (log_q - log_m)).sum(-1))
    consistency = (js * mask).sum() / b * temperature**2
    total = classification + weight * consistency
    return total, {
        "classification": classification,
        "consistency": consistency,
        "clean_ce": clean_ce.mean() * a,
        "noisy_ce": (noisy_ce * mask).sum() / mask.sum().clamp_min(1) * a,
    }
