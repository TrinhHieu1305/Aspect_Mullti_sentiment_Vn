"""Ablatable text-first fusion with bounded residuals and weak relevance targets."""

import torch
from torch import nn
from torch.nn import functional as F
from fcmf_framework.text_centric import TextCentricFusion
from fcmf_framework.roi_modeling import BoxMultiHeadedAttention


VARIANTS = ("F0", "F1", "F2", "F3", "F4", "F5")


class Content2Fusion(nn.Module):
    def __init__(
        self,
        hidden_size=768,
        aspect=True,
        reliability=True,
        dropout=0.2,
        visual_ratio=0.5,
        adaptive=None,
    ):
        super().__init__()
        if not 0 <= dropout <= 1 or not 0 <= visual_ratio <= 1:
            raise ValueError("dropout and visual_ratio must be in [0,1]")
        self.use_aspect, self.use_reliability = aspect, reliability
        self.modality_dropout, self.visual_ratio = dropout, visual_ratio
        self.image_projection = nn.Linear(2048, hidden_size)
        self.roi_projection = nn.Linear(2048, hidden_size)
        self.geometry = BoxMultiHeadedAttention(8, hidden_size)
        self.aspect = nn.Embedding(6, hidden_size) if aspect else None
        self.query = nn.Linear(hidden_size * (2 if aspect else 1), hidden_size)
        self.gates = (
            nn.Linear(hidden_size * 4, 2) if (aspect if adaptive is None else adaptive) else None
        )
        if reliability:
            self.relevance = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_size * 2, hidden_size),
                        nn.GELU(),
                        nn.Linear(hidden_size, 1),
                    )
                    for _ in range(3)
                ]
            )

    def relevance_logits(self, text, aspect, image, roi):
        return torch.cat(
            [
                net(torch.cat(pair, -1))
                for net, pair in zip(
                    self.relevance, ((text, image), (aspect, image), (aspect, roi))
                )
            ],
            -1,
        )

    def forward(
        self, text, images, regions, coords, aspect_ids, image_mask, roi_mask, support="full"
    ):
        if support not in ("full", "no_image", "no_roi", "no_visual"):
            raise ValueError("Invalid support")
        imask, rmask = image_mask.bool(), roi_mask.bool()
        if self.training and self.modality_dropout:
            keep = torch.rand(text.size(0), 2, device=text.device) >= self.modality_dropout
            imask = imask & keep[:, :1]
            rmask = rmask & keep[:, 1:, None]
        if support in ("no_image", "no_visual"):
            imask = torch.zeros_like(imask)
        if support in ("no_roi", "no_visual"):
            rmask = torch.zeros_like(rmask)
        aspect = self.aspect(aspect_ids) if self.use_aspect else torch.zeros_like(text)
        query = self.query(torch.cat((text, aspect), -1) if self.use_aspect else text)
        b, n, patches, _ = images.shape
        image_tokens = self.image_projection(images).reshape(b, n * patches, -1)
        image, has_i = TextCentricFusion.pool(
            query, image_tokens, imask[:, :, None].expand(b, n, patches).reshape(b, -1)
        )
        roi_tokens = self.roi_projection(regions)
        _, _, r, h = roi_tokens.shape
        flat = roi_tokens.reshape(b * n, r, h)
        roi_tokens = self.geometry(
            flat,
            flat,
            flat,
            coords.reshape(b * n, r, 4),
            mask=rmask.reshape(b * n, 1, r).expand(-1, r, -1),
        ).reshape(b, n * r, h)
        roi, has_r = TextCentricFusion.pool(query, roi_tokens, rmask.reshape(b, n * r))
        availability = torch.stack((has_i, has_r), -1)
        gates = (
            0.5 * self.gates(torch.cat((text, aspect, image, roi), -1)).sigmoid()
            if self.gates is not None
            else text.new_full((b, 2), 0.25)
        )
        rel_logits = (
            self.relevance_logits(text, aspect, image, roi) if self.use_reliability else None
        )
        if rel_logits is not None:
            relevance = rel_logits.sigmoid()
            gates = gates * torch.stack((relevance[:, 0] * relevance[:, 1], relevance[:, 2]), -1)
        gates = gates * availability.to(gates.dtype)
        # Bound each projected support norm before gating, leaving text unchanged.
        budget = self.visual_ratio * text.float().norm(dim=-1, keepdim=True)

        def bound(value):
            norm = value.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return value * (budget / norm).clamp(max=1).to(value.dtype)

        image_delta, roi_delta = gates[:, :1] * bound(image), gates[:, 1:] * bound(roi)
        fused = text + image_delta + roi_delta
        return fused, dict(
            gates=gates,
            availability=availability,
            relevance_logits=rel_logits,
            text=text,
            aspect=aspect,
            image=image,
            roi=roi,
            text_norm=text.float().norm(dim=-1),
            support_norm=(image_delta + roi_delta).float().norm(dim=-1),
        )


def weak_relevance_loss(fusion, diagnostics, donor=None):
    """Matched pairs are weak positives; shifted/previous visuals are weak negatives.

    Not human relevance labels. Skip unavailable streams and missing donors.
    """
    logits = diagnostics["relevance_logits"]
    if logits is None:
        return diagnostics["text"].sum() * 0, None
    mask = diagnostics["availability"][:, [0, 0, 1]]
    positives = F.binary_cross_entropy_with_logits(
        logits.float(), torch.ones_like(logits.float()), reduction="none"
    )
    terms = [positives[mask].mean()] if mask.any() else []
    if donor is not None:
        # Detach donor visual features; current query/relevance network receive gradients.
        negative = fusion.relevance_logits(
            diagnostics["text"],
            diagnostics["aspect"],
            donor["image"].detach(),
            donor["roi"].detach(),
        )
        neg_mask = mask & donor["availability"][:, [0, 0, 1]]
        if neg_mask.any():
            terms.append(
                F.binary_cross_entropy_with_logits(
                    negative.float()[neg_mask], torch.zeros_like(negative.float()[neg_mask])
                )
            )
    return torch.stack(terms).mean() if terms else logits.sum() * 0, {
        k: diagnostics[k].detach() for k in ("image", "roi", "availability")
    }
