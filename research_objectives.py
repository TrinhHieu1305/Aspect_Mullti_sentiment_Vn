"""Visual modality dropout and paired-view consistency for multimodal FCMF."""
import math

import torch
from torch.nn import functional as F


def drop_visual_modalities(image_available, roi_available, probability):
    """Drop each visual modality per sample, preserving existing missing masks.

    Image masks have shape [B, I], ROI masks [B, I, R]. Image and ROI
    modalities are sampled independently; callers apply this during training.
    Input masks are never modified in place.
    """
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Modality dropout probability must be finite and in [0, 1]')
    if image_available.ndim != 2 or roi_available.ndim != 3:
        raise ValueError('Expected image [B, I] and ROI [B, I, R] availability masks')
    if image_available.shape != roi_available.shape[:2]:
        raise ValueError('Image and ROI masks must share batch and image dimensions')
    if image_available.device != roi_available.device:
        raise ValueError('Image and ROI masks must be on the same device')
    if image_available.dtype != torch.bool or roi_available.dtype != torch.bool:
        raise ValueError('Availability masks must be boolean')
    if probability == 0:
        return image_available.clone(), roi_available.clone()
    keep = torch.rand(image_available.shape[0], 2, device=image_available.device) >= probability
    return (image_available & keep[:, 0, None],
            roi_available & keep[:, 1, None, None])


def symmetric_js_divergence(clean_logits, noisy_logits, temperature=1.0):
    """Mean Jensen-Shannon divergence with gradients through both views.

    The last dimension holds classes. Float32 log probabilities and logaddexp
    avoid overflow for mixed precision logits and confident predictions.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Consistency temperature must be finite and positive')
    if clean_logits.shape != noisy_logits.shape or clean_logits.ndim < 2:
        raise ValueError('Paired logits must share shape [..., classes]')
    if clean_logits.numel() == 0:
        raise ValueError('Paired logits must be nonempty')
    log_p = F.log_softmax(clean_logits.float() / temperature, dim=-1)
    log_q = F.log_softmax(noisy_logits.float() / temperature, dim=-1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    js = 0.5 * ((log_p.exp() * (log_p - log_m)).sum(dim=-1)
                + (log_q.exp() * (log_q - log_m)).sum(dim=-1))
    return js.mean() * temperature ** 2
