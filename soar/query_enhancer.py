"""Prior-aware selection (PAQS) and language-aware query enhancement (LAQE)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PriorAwareQuerySelector(nn.Module):
    """Select proposal queries closest to foreground prior peaks (Eq. 5-7)."""

    def __init__(self, alpha: float = 1.0, peak_threshold: float = 0.2,
                 peak_kernel: int = 3, max_peaks: int = 100,
                 selection_mode: str = 'distance',
                 tie_eps: float = 1e-4) -> None:
        super().__init__()
        if peak_kernel % 2 != 1:
            raise ValueError('peak_kernel must be odd')
        if selection_mode not in {'distance', 'hybrid'}:
            raise ValueError("selection_mode must be 'distance' or 'hybrid'")
        self.alpha = alpha
        self.peak_threshold = peak_threshold
        self.peak_kernel = peak_kernel
        self.max_peaks = max_peaks
        self.selection_mode = selection_mode
        self.tie_eps = tie_eps

    def extract_peaks(self, prior: Tensor) -> list[Tensor]:
        if prior.ndim != 3:
            raise ValueError('prior must have shape [B,H,W]')
        pooled = F.max_pool2d(prior[:, None], self.peak_kernel, 1,
                             self.peak_kernel // 2)[:, 0]
        keep = (prior >= pooled) & (prior >= self.peak_threshold)
        outputs = []
        height, width = prior.shape[-2:]
        for image, mask in zip(prior, keep):
            yx = mask.nonzero()
            if yx.numel() == 0:
                outputs.append(prior.new_empty(0, 2))
                continue
            scores = image[mask]
            order = scores.topk(min(self.max_peaks, scores.numel())).indices
            yx = yx[order].to(prior.dtype)
            # Pixel centres, matching DINO's normalized reference convention.
            outputs.append(torch.stack(((yx[:, 1] + .5) / width,
                                        (yx[:, 0] + .5) / height), -1))
        return outputs

    def forward(self, objectness: Tensor, reference_points: Tensor,
                prior: Tensor, topk: int) -> tuple[Tensor, Tensor, list[Tensor]]:
        if objectness.ndim != 2 or reference_points.shape[:2] != objectness.shape:
            raise ValueError('expected scores [B,N] and references [B,N,2+]')
        if topk > objectness.shape[1]:
            raise ValueError('topk exceeds the number of proposals')
        peaks = self.extract_peaks(prior)
        combined = objectness.clone()
        for index, sample_peaks in enumerate(peaks):
            if sample_peaks.numel() == 0:
                continue
            if self.selection_mode == 'hybrid':
                if self.alpha == 0:
                    continue
                distances = torch.cdist(reference_points[index, :, :2], sample_peaks)
                nearest = distances.amin(-1) / (2 ** .5)
                combined[index] = objectness[index] - self.alpha * nearest
            else:
                # Eq. (6)-(7): rank by negative squared L2 distance to nearest peak.
                sq_distances = torch.cdist(
                    reference_points[index, :, :2], sample_peaks).square()
                min_sq_dist = sq_distances.amin(-1)
                combined[index] = -min_sq_dist + self.tie_eps * objectness[index].sigmoid()
        indices = combined.topk(topk, dim=1).indices
        return indices, combined, peaks


class _CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, ffn_dims: int,
                 dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(nn.Linear(embed_dims, ffn_dims), nn.GELU(),
                                 nn.Dropout(dropout),
                                 nn.Linear(ffn_dims, embed_dims))
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, query: Tensor, memory: Tensor,
                memory_padding_mask: Tensor | None = None) -> Tensor:
        value, _ = self.attention(query, memory, memory,
                                  key_padding_mask=memory_padding_mask,
                                  need_weights=False)
        query = self.norm1(query + value)
        return self.norm2(query + self.ffn(query))


class LanguageAwareQueryEnhancer(nn.Module):
    """Bidirectional I2T + T2I cross attention (LAQE, Eq. 8-9, Fig. 3)."""

    def __init__(self, visual_dims: int = 256, text_dims: int = 1024,
                 num_heads: int = 8, ffn_dims: int = 1024,
                 dropout: float = 0., enabled: bool = True,
                 gate_init: float = 0.1) -> None:
        super().__init__()
        self.enabled = enabled
        self.text_in = nn.Linear(text_dims, visual_dims)
        self.text_to_visual = _CrossAttentionBlock(
            visual_dims, num_heads, ffn_dims, dropout)
        self.visual_to_text = _CrossAttentionBlock(
            visual_dims, num_heads, ffn_dims, dropout)
        self.visual_gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, visual: Tensor, text: Tensor,
                text_padding_mask: Tensor | None = None,
                return_text: bool = False):
        if not self.enabled:
            if return_text:
                if text.ndim == 2:
                    text = text.unsqueeze(0).expand(visual.shape[0], -1, -1)
                return visual, self.text_in(text)
            return visual
        if text.ndim == 2:
            text = text.unsqueeze(0).expand(visual.shape[0], -1, -1)
        if text.shape[0] != visual.shape[0]:
            raise ValueError('text batch must be one or match visual batch')
        text = self.text_in(text)
        # I2T-Attn (Eq. 8): text queries visual proposals.
        text_enhanced = self.text_to_visual(text, visual)
        # T2I-Attn (Eq. 9): visual queries enhanced text features.
        visual_enhanced = self.visual_to_text(
            visual, text_enhanced, text_padding_mask)
        # Learnable residual gate keeps warm-started visual features intact.
        visual_out = visual + torch.tanh(self.visual_gate) * (visual_enhanced - visual)
        if return_text:
            return visual_out, text_enhanced
        return visual_out
