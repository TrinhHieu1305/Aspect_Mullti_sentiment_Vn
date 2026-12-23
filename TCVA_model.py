"""TCVA model and checkpoint transfer from the VN_SCL text encoder."""

from pathlib import Path

import torch
from torch import nn
from TCVA_fusion import Content2Fusion, VARIANTS


class Content2Model(nn.Module):
    """Use legacy FCMF for F0–F1 and text-first residual fusion for F2–F5."""

    def __init__(
        self,
        pretrained_model,
        variant="F5",
        visual_dropout=0.2,
        encoder=None,
        num_imgs=7,
        num_rois=4,
        disable_aspect=False,
        disable_reliability=False,
        disable_modality_dropout=False,
        feature_config=None,
        aspect_attention=False,
        disable_adaptive_fusion=False,
        disable_image=False,
        disable_roi=False,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unknown variant")
        self.variant = variant
        self.feature_config = feature_config
        self.disable_image, self.disable_roi = disable_image, disable_roi
        if (disable_image or disable_roi) and variant in ("F0", "F1"):
            raise ValueError("Training modality ablation requires residual F2-F5")
        if (aspect_attention or disable_adaptive_fusion) and variant in ("F0", "F1"):
            raise ValueError("Token aspect attention requires residual fusion F2-F5")
        if variant == "F0" and feature_config is not None:
            raise ValueError("F0 cannot use enhanced feature config")
        self.support = "full"
        if variant in ("F0", "F1"):
            from fcmf_framework.fcmf_modeling import FCMF

            self.legacy = FCMF(
                pretrained_model,
                text_encoder="phobert",
                num_imgs=num_imgs,
                num_roi=num_rois,
                feature_config=feature_config,
            )
        else:
            if encoder is None:
                from transformers import AutoModel

                encoder = AutoModel.from_pretrained(pretrained_model, local_files_only=True)
            self.encoder = encoder
            if aspect_attention:
                from TCVA_components import AspectAttention

                self.aspect_attention = AspectAttention(
                    encoder.config.hidden_size, not disable_aspect
                )
            if feature_config is not None:
                from linguistic_enhancement import LinguisticEnhancement

                self.enhancement = LinguisticEnhancement(
                    len(feature_config["names"]),
                    encoder.config.hidden_size,
                    feature_config.get("residual_limit", 0.5),
                    feature_config.get("zero_init", False),
                )
            h = encoder.config.hidden_size
            self.dropout = nn.Dropout(encoder.config.hidden_dropout_prob)
            self.classifier = nn.Linear(h, 4)
            self.fusion = Content2Fusion(
                h,
                aspect=variant in ("F3", "F4", "F5") and not disable_aspect,
                reliability=variant in ("F4", "F5") and not disable_reliability,
                dropout=visual_dropout if variant == "F5" and not disable_modality_dropout else 0,
                adaptive=variant in ("F3", "F4", "F5") and not disable_adaptive_fusion,
            )

    def forward(self, encoded, aspect):
        images, roi, coords, ids, types, mask, added, labels, imask, rmask = encoded[:10]
        cues = encoded[10] if len(encoded) > 10 else None
        if self.disable_image:
            imask = torch.zeros_like(imask)
        if self.disable_roi:
            rmask = torch.zeros_like(rmask)
        if self.feature_config is not None and cues is None:
            raise ValueError("Missing raw linguistic features for Enhanced Text")
        if hasattr(self, "legacy"):
            if self.support != "full":
                raise ValueError("F0/F1 use feature stress evaluation, not residual no_visual mode")
            logits = self.legacy(
                ids[:, aspect],
                images,
                roi,
                coords,
                types[:, aspect],
                mask[:, aspect],
                added[:, aspect],
                linguistic_features=cues,
            )
            return logits, None
        tokens = self.encoder(
            input_ids=ids[:, aspect], attention_mask=mask[:, aspect]
        ).last_hidden_state
        text = tokens[:, 0]
        if self.feature_config is not None:
            text = self.enhancement(text, cues)
        aspects = torch.full((text.size(0),), aspect, device=text.device, dtype=torch.long)
        if hasattr(self, "aspect_attention"):
            text = self.aspect_attention(text, tokens, mask[:, aspect], aspects)
        fused, diagnostics = self.fusion(
            text, images, roi, coords, aspects, imask, rmask, self.support
        )
        diagnostics["text_logits"] = self.classifier(text)
        return self.classifier(self.dropout(fused)), diagnostics


def transfer_text_checkpoint(
    model,
    path,
    expected_metadata,
    label_field,
    expected_train_sha=None,
    plain_control=False,
    expected_protocol=None,
    expected_data_fingerprints=None,
    cross_label_transfer=False,
    c4_lock=None,
    expected_seed=None,
):
    """Load compatible VN_SCL weights, keeping a fresh classifier when labels change."""
    from phobert_common.config import file_hash

    source_hash = file_hash(path)
    if c4_lock is not None:
        from vnscl_metrics import locked_c4

        selected, item, experiment = locked_c4(c4_lock, expected_seed)
        if Path(path).resolve() != selected or source_hash != item["checkpoint"]:
            raise ValueError("Locked C4 checkpoint mismatch")
        if expected_data_fingerprints is None or expected_protocol is None:
            raise ValueError("Locked transfer requires dataset and metric identities")
        expected_data_fingerprints = {
            key: expected_data_fingerprints[key] for key in ("train", "dev")
        }
        if (
            experiment["data"] != expected_data_fingerprints
            or experiment["metric"] != expected_protocol
        ):
            raise ValueError("Locked C4 experiment mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("training_config", {})
    if config.get("dev_only") and c4_lock is None:
        raise ValueError("Dev-only C4 requires --c4_lock")
    if c4_lock is not None and (
        not config.get("dev_only")
        or config.get("seed") != expected_seed
        or any(config.get(k) != v for k, v in item["config"].items())
    ):
        raise ValueError("Locked C4 training configuration mismatch")
    if expected_protocol is not None and checkpoint.get("metric_protocol") != expected_protocol:
        raise ValueError("Content-1 source metric protocol mismatch")
    if (
        expected_data_fingerprints is not None
        and checkpoint.get("data_fingerprints") != expected_data_fingerprints
    ):
        raise ValueError("Content-1 source split fingerprints mismatch")
    metadata = checkpoint.get("text_metadata", {})
    source_label = metadata.get("label_field")
    if metadata.get("format") not in ("phobert-text-only-v2", "phobert-text-only-v3"):
        raise ValueError("Expected text-only v2/v3 checkpoint")
    if cross_label_transfer:
        if (source_label, label_field) != ("text_label", "text_img_label"):
            raise ValueError("Cross-label transfer requires text_label -> text_img_label")
    elif source_label != label_field:
        raise ValueError("Expected text-only checkpoint with matching label_field")
    if plain_control:
        if metadata.get("format") != "phobert-text-only-v2" or checkpoint.get(
            "training_config", {}
        ).get("consistency_learning"):
            raise ValueError(
                "Plain control requires supervised v2 text checkpoint without consistency"
            )
    else:
        if not checkpoint.get("training_config", {}).get("consistency_learning", False):
            raise ValueError("Enhanced source must record consistency_learning=True from content 1")
        evidence = checkpoint.get("consistency_evidence") or {}
        if (
            evidence.get("pair_mask", 0) <= 0
            or checkpoint.get("training_config", {}).get("consistency_weight", 1) <= 0
        ):
            raise ValueError("Enhanced source lacks effective consistency evidence")
    if metadata.get("linguistic_features") != model.feature_config:
        raise ValueError("Enhanced feature configuration mismatch")
    for key in ("config", "vocab", "merges", "preprocessing", "max_length", "aspects"):
        if metadata.get(key) != expected_metadata.get(key):
            raise ValueError(f"Enhanced text identity mismatch: {key}")
    if (
        expected_train_sha is not None
        and checkpoint.get("data_fingerprints", {}).get("train") != expected_train_sha
    ):
        raise ValueError("Enhanced source train fingerprint mismatch")
    state = checkpoint["model_state_dict"]
    encoder_state = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}
    classifier_state = {
        k[len("classifier.") :]: v for k, v in state.items() if k.startswith("classifier.")
    }
    encoder = model.legacy.bert.cell if hasattr(model, "legacy") else model.encoder
    classifier = model.legacy.classifier if hasattr(model, "legacy") else model.classifier
    encoder.load_state_dict(encoder_state, strict=True)
    # A different target needs its own freshly initialized decision boundary.
    if not cross_label_transfer:
        classifier.load_state_dict(classifier_state, strict=True)
    if model.feature_config is not None:
        enhancement = (
            model.legacy.text_enhancement if hasattr(model, "legacy") else model.enhancement
        )
        enhancement.load_state_dict(
            {k[len("enhancement.") :]: v for k, v in state.items() if k.startswith("enhancement.")},
            strict=True,
        )
    return dict(
        path=str(path),
        sha256=source_hash,
        epoch=checkpoint.get("epoch"),
        training_config=checkpoint.get("training_config", {}),
        plain_control=plain_control,
        source_label_field=source_label,
        target_label_field=label_field,
        classifier_transfer="fresh_target_head" if cross_label_transfer else "source_head",
    )
