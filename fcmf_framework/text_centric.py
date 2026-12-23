"""Text residual with aspect-conditioned, bounded visual support."""
import torch
from torch import nn


class TextCentricFusion(nn.Module):
    def __init__(self, hidden_size=768, num_aspects=6):
        super().__init__()
        self.aspect_embedding = nn.Embedding(num_aspects, hidden_size)
        self.query = nn.Linear(hidden_size * 2, hidden_size)
        self.image_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.roi_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate = nn.Sequential(nn.Linear(hidden_size * 4, hidden_size), nn.GELU(),
                                  nn.Linear(hidden_size, 2))
        nn.init.constant_(self.gate[-1].bias, -2.0)

    @staticmethod
    def pool(query, values, mask):
        if mask is None:
            raise ValueError('Text-centric fusion requires explicit availability masks')
        if mask.shape != values.shape[:2]:
            raise ValueError('Availability mask shape must match visual tokens')
        mask = mask.bool()
        scores = (values * query.unsqueeze(1)).sum(-1) / query.shape[-1] ** 0.5
        weights = scores.float().masked_fill(~mask, -1e4).softmax(-1) * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        return (values * weights.to(values.dtype).unsqueeze(-1)).sum(1), mask.any(-1)

    def forward(self, text, images, regions, aspect_ids, image_mask, roi_mask):
        if aspect_ids is None or aspect_ids.shape != (text.shape[0],):
            raise ValueError('aspect_ids must have shape [batch] for text-centric fusion')
        aspect = self.aspect_embedding(aspect_ids)
        query = self.query(torch.cat((text, aspect), -1))
        image, has_image = self.pool(query, images, image_mask)
        region, has_roi = self.pool(query, regions, roi_mask)
        gates = self.gate(torch.cat((text, aspect, image, region), -1)).sigmoid() * 0.5
        gates = gates * torch.stack((has_image, has_roi), -1).to(gates.dtype)
        # Unit text residual; each auxiliary coefficient is bounded by 0.5.
        output = text + gates[:, :1] * self.image_projection(image) + gates[:, 1:] * self.roi_projection(region)
        return output, gates
