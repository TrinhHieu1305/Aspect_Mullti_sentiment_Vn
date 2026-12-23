"""Locked primary comparison protocol for new thesis runs."""

VERSION = "vi-sentiment-fixed4-v1"
LABELS = [0, 1, 2, 3]
PRIMARY_LABEL_FIELD = "text_label"
ASSUMPTIONS = {
    "empty_text_labels": "all six aspects None; annotation meaning still needs human verification",
    "primary_metric": "macro over four fixed polarity classes, then unweighted mean over six aspects",
    "legacy_metric": "observed-union macro reported separately; never pool with fixed-four primary",
    "cnn_policy": "frozen parameters and eval BatchNorm for all content2 variants",
    "text_input": "aspect prefix + review; no image-derived auxiliary labels",
    "split_selection": "best dev primary F1; test only after selection",
}
