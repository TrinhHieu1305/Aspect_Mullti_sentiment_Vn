"""A text classifier with optional, masked visual residuals."""
import torch
from torch import nn
from .text_centric import TextCentricFusion
from .roi_modeling import BoxMultiHeadedAttention


class TextVisualAssistedHead(nn.Module):
    def __init__(self, hidden_size=768, visual_dropout=0.2):
        super().__init__()
        self.image_projection = nn.Linear(2048, hidden_size)
        self.roi_projection = nn.Linear(2048, hidden_size)
        self.geometry = BoxMultiHeadedAttention(8, hidden_size)
        self.fusion = TextCentricFusion(hidden_size)
        self.visual_dropout = visual_dropout

    def forward(self, text, images, regions, coords, aspect_ids, image_mask, roi_mask,
                support='full'):
        batch = text.shape[0]
        if support not in ('full', 'no_image', 'no_roi', 'text_only'):
            raise ValueError('Unknown visual support mode')
        if images is None and regions is None:
            return text, text.new_zeros(batch, 2)
        if image_mask is None or roi_mask is None:
            raise ValueError('Explicit visual availability masks required')
        imask, rmask = image_mask.bool(), roi_mask.bool()
        if self.training:
            keep = torch.rand(batch, 2, device=text.device) >= self.visual_dropout
            imask = imask & keep[:, :1]
            rmask = rmask & keep[:, 1:, None]
        if support in ('no_image', 'text_only'):
            imask = torch.zeros_like(imask)
        if support in ('no_roi', 'text_only'):
            rmask = torch.zeros_like(rmask)
        image_tokens = self.image_projection(images)
        # Text selects spatial patches within each image before fusion pooling.
        spatial_mask = imask[:, :, None].expand(*images.shape[:3])
        flat_query = text[:, None, :].expand(-1, images.shape[1], -1).reshape(-1, text.shape[-1])
        pooled, _ = TextCentricFusion.pool(flat_query, image_tokens.flatten(0, 1),
                                         spatial_mask.flatten(0, 1))
        pooled = pooled.reshape(batch, images.shape[1], -1)
        region_tokens = self.roi_projection(regions)
        b, n, r, h = region_tokens.shape
        region_tokens = self.geometry(region_tokens.reshape(b*n, r, h),
                                      region_tokens.reshape(b*n, r, h),
                                      region_tokens.reshape(b*n, r, h), coords.reshape(b*n, r, 4),
                                      mask=rmask.reshape(b*n, 1, r).expand(-1, r, -1))
        region_tokens = region_tokens.reshape(b, n*r, h)
        return self.fusion(text, pooled, region_tokens, aspect_ids, imask, rmask.reshape(b, n*r))
