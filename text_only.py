"""Aspect-conditioned PhoBERT baseline. No visual inputs or visual imports."""

import torch
from torch import nn
from phobert_common.preprocessing.normalization_v3 import safe_text
from baseline_data import ASPECTS, POLARITIES, labels_for, read_split

__all__ = [
    "ASPECTS",
    "POLARITIES",
    "labels_for",
    "read_split",
    "TextOnlyDataset",
    "TextOnlyClassifier",
]


class TextOnlyDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records,
        tokenizer,
        preprocess,
        label_field="text_label",
        augmenter=None,
        pair_strategy="raw_normalized",
        feature_config=None,
    ):
        self.feature_config = feature_config
        self.records = records
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        self.augmenter = augmenter
        self.epoch = 0
        if pair_strategy not in ("raw_normalized", "normalized_surface"):
            raise ValueError("Unknown pair strategy")
        self.pair_strategy = pair_strategy
        self.surfaces = None
        if augmenter is not None and pair_strategy == "normalized_surface":
            if not hasattr(preprocess, "normalize_text") or not hasattr(
                preprocess, "segment_surface"
            ):
                raise TypeError(
                    "normalized_surface requires normalize_text and segment_surface methods"
                )
            self.surfaces = [
                preprocess.normalize_text(safe_text(row["comment"])) for row in records
            ]
        self.texts = [preprocess(safe_text(row["comment"])) for row in records]
        self.labels = [labels_for(row, label_field) for row in records]

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def encode(self, text):
        tokens = [
            self.tokenizer(
                f"{a.lower().replace('_', ' ')} </s></s> {text}",
                max_length=170,
                truncation=True,
                padding="max_length",
            )
            for a in ASPECTS
        ]
        return {
            key: torch.tensor([t[key] for t in tokens], dtype=torch.long)
            for key in ("input_ids", "attention_mask")
        }

    def __getitem__(self, index):
        # Single sequence: same aspect/review prefix as FCMF, no auxiliary visual labels.
        result = self.encode(self.texts[index])
        if self.feature_config is not None:
            from linguistic_features import vector

            result["linguistic_features"] = torch.tensor(
                vector(self.records[index]["comment"], self.feature_config), dtype=torch.float32
            )
        result["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        if self.augmenter is not None:
            raw = safe_text(self.records[index]["comment"])
            source = self.surfaces[index] if self.surfaces is not None else raw
            noisy_raw = self.augmenter(source, sample_id=index, epoch=self.epoch)
            noisy_text = (
                self.preprocess.segment_surface(noisy_raw)
                if self.surfaces is not None
                else self.preprocess(noisy_raw)
            )
            noisy = self.encode(noisy_text)
            result.update(
                noisy_input_ids=noisy["input_ids"],
                noisy_attention_mask=noisy["attention_mask"],
                pair_mask=torch.tensor(
                    not torch.equal(result["input_ids"], noisy["input_ids"])
                    or not torch.equal(result["attention_mask"], noisy["attention_mask"])
                ),
                raw_changed=torch.tensor(source != noisy_raw),
                processed_changed=torch.tensor(self.texts[index] != noisy_text),
            )
            result["token_changed"] = result["pair_mask"].clone()
            result["feature_changed"] = torch.tensor(False)
            if self.feature_config is not None:
                from linguistic_features import vector

                # No augmentation means the two views must retain identical raw cues.
                feature_text = noisy_raw if source != noisy_raw else raw
                result["noisy_linguistic_features"] = torch.tensor(
                    vector(feature_text, self.feature_config), dtype=torch.float32
                )
                result["feature_changed"] = ~torch.isclose(
                    result["linguistic_features"], result["noisy_linguistic_features"]
                ).all()
                result["pair_mask"] = result["pair_mask"] | result["feature_changed"]
            if hasattr(self.augmenter, "draw"):
                result["noise_kind"] = self.augmenter.draw(index, self.epoch)[1] or "skipped"
            if getattr(self.augmenter, "guard", False):
                # Conservatively reject saturated sequences, including exact fits.
                saturated = any(
                    view["attention_mask"].bool().all(dim=1).any().item()
                    for view in (result, noisy)
                )
                unsafe = self.augmenter.cues(source) != self.augmenter.cues(noisy_raw)
                result["rejected_cues"] = torch.tensor(unsafe)
                result["rejected_length"] = torch.tensor(saturated)
                if saturated or unsafe:
                    result["pair_mask"] = torch.tensor(False)
        return result


class TextOnlyClassifier(nn.Module):
    def __init__(self, pretrained_model=None, encoder=None, feature_config=None):
        super().__init__()
        if encoder is None:
            from transformers import AutoModel

            encoder = AutoModel.from_pretrained(pretrained_model, local_files_only=True)
        self.encoder = encoder
        self.feature_config = feature_config
        if feature_config is not None:
            from linguistic_enhancement import LinguisticEnhancement

            self.enhancement = LinguisticEnhancement(
                len(feature_config["names"]),
                encoder.config.hidden_size,
                feature_config.get("residual_limit", 0.5),
                feature_config.get("zero_init", False),
            )
        self.dropout = nn.Dropout(encoder.config.hidden_dropout_prob)
        self.classifier = nn.Linear(encoder.config.hidden_size, 4)

    def forward(
        self, input_ids, attention_mask, linguistic_features=None, return_representation=False
    ):
        shape = input_ids.shape
        encoded = self.encoder(
            input_ids=input_ids.reshape(-1, shape[-1]),
            attention_mask=attention_mask.reshape(-1, shape[-1]),
        )
        representation = encoded.last_hidden_state[:, 0]
        if self.feature_config is not None:
            if linguistic_features is None or linguistic_features.shape != (
                shape[0],
                len(self.feature_config["names"]),
            ):
                raise ValueError("Expected raw linguistic features [B,feature_size]")
            cues = (
                linguistic_features[:, None, :]
                .expand(-1, shape[1], -1)
                .reshape(-1, linguistic_features.size(-1))
            )
            representation = self.enhancement(representation, cues)
        elif linguistic_features is not None:
            raise ValueError("Features supplied to a model without enhancement")
        logits = self.classifier(self.dropout(representation)).reshape(*shape[:-1], 4)
        if return_representation:
            return logits, representation.reshape(*shape[:-1], -1)
        return logits
