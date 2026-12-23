"""Bounded residual enhancement of PhoBERT using explicit raw-text cues."""

import torch
from torch import nn


class LinguisticEnhancement(nn.Module):
    def __init__(self, feature_size, hidden_size, residual_limit=0.5, zero_init=False):
        super().__init__()
        if not 0 <= residual_limit <= 1:
            raise ValueError("residual_limit must be in [0,1]")
        self.residual_limit = residual_limit
        self.projection = nn.Sequential(
            nn.Linear(feature_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size)
        )
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        nn.init.constant_(self.gate.bias, -2.0)
        if zero_init:
            nn.init.zeros_(self.projection[-1].weight)
            nn.init.zeros_(self.projection[-1].bias)

    def forward(self, text, features):
        projected = self.projection(features.to(text.dtype))
        budget = self.residual_limit * text.float().norm(dim=-1, keepdim=True)
        scale = (budget / projected.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1)
        projected = projected * scale.to(projected.dtype)
        gate = self.gate(torch.cat((text, projected), -1)).sigmoid()
        return text + gate * projected
