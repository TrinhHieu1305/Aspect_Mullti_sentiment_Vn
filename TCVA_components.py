"""Optional token-level aspect attention; the transferred text path starts unchanged."""

import torch
from torch import nn


class AspectAttention(nn.Module):
    def __init__(self, hidden_size, use_aspect=True):
        super().__init__()
        self.aspects = nn.Embedding(6, hidden_size) if use_aspect else None
        self.query = nn.Linear(hidden_size * (2 if use_aspect else 1), hidden_size)
        self.projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, text, tokens, attention_mask, aspect_ids):
        query = self.query(
            torch.cat((text, self.aspects(aspect_ids)), -1) if self.aspects is not None else text
        )
        mask = attention_mask.bool()
        scores = (tokens * query[:, None]).sum(-1).float() / tokens.size(-1) ** 0.5
        weights = scores.masked_fill(~mask, -1e4).softmax(-1) * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        pooled = (tokens * weights.to(tokens.dtype)[:, :, None]).sum(1)
        return text + self.scale.tanh() * self.projection(pooled)
