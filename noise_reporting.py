"""Metrics for raw reviews changed by frozen rules, not all possible noisy text."""

from phobert_common.preprocessing.normalization_v3 import VietnameseNormalizerV3, validate_mode
from phobert_common.preprocessing.vietnamese import normalize


def subset_normalizer(mode):
    validate_mode(mode)
    # Both off and v3 use exactly the same frozen evaluation subset.
    return VietnameseNormalizerV3()


def noise_mask(texts, mode="rules_v3"):
    from phobert_common.preprocessing.normalization_v3 import safe_text

    normalizer = subset_normalizer(mode)
    return [normalizer(safe_text(text)) != normalize(safe_text(text)) for text in texts]


def noise_metrics(mask, true_batches, predicted_batches, mode="rules_v3", *, fixed_labels=False):
    """Score the subset with observed classes or the locked four-class protocol."""
    import numpy as np
    from sklearn.metrics import precision_recall_fscore_support
    from research_protocol import LABELS

    selected = np.asarray(mask, dtype=bool)
    normalizer = subset_normalizer(mode)
    result = {
        "definition": "raw text changed by "
        + normalizer.metadata["mode"]
        + " (excluding NFC/whitespace alone)",
        "preprocessing": normalizer.metadata,
        "count": int(selected.sum()),
        "aspects": {},
        "macro_f1": None,
    }
    for aspect in true_batches:
        truth = np.concatenate(true_batches[aspect])
        predicted = np.concatenate(predicted_batches[aspect])
        if len(truth) != len(selected) or len(predicted) != len(selected):
            raise ValueError("Noise subset must align with sequential evaluation records")
        if result["count"]:
            p, r, f, _ = precision_recall_fscore_support(
                truth[selected],
                predicted[selected],
                labels=LABELS if fixed_labels else None,
                average="macro",
                zero_division=0,
            )
            result["aspects"][aspect] = [float(p), float(r), float(f)]
    if result["aspects"]:
        result["macro_f1"] = sum(x[2] for x in result["aspects"].values()) / len(result["aspects"])
    return result
