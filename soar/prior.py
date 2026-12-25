"""Foreground-prior generation used by SOAR (Section 3.1, Alg. 1, Eq. 1-4).

Implements Dynamic Background Representation (DBR) with 3x3 regional background
tokens initialized by regional GAP, per-level region positional encodings added
to both background tokens and their corresponding image tokens (Table 7:
GAP_area+Pos), region-exclusive attention refinement, scaled negative cosine
similarity foreground priors, Gaussian box supervision, and multi-scale L2 loss.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RegionalBackgroundPrior(nn.Module):
    """Estimate multi-scale foreground priors with region-restricted background tokens."""

    def __init__(self, embed_dims: int = 256, num_heads: int = 8,
                 grid_size: int = 3, num_levels: int = 4,
                 ffn_ratio: int = 2, eps: float = 1e-6) -> None:
        super().__init__()
        if embed_dims % num_heads:
            raise ValueError('embed_dims must be divisible by num_heads')
        self.grid_size = grid_size
        self.num_levels = num_levels
        self.eps = eps
        tokens = grid_size * grid_size
        self.token_residual = nn.Parameter(
            torch.zeros(num_levels, tokens, embed_dims))
        # Per-level regional positional encodings applied to BOTH background
        # tokens and corresponding regional image tokens (Table 7: GAP_area+Pos).
        self.position = nn.Parameter(torch.empty(num_levels, tokens, embed_dims))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(embed_dims, num_heads, batch_first=True)
            for _ in range(num_levels)
        ])
        self.norm1 = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_levels)
        ])
        ffn_dims = embed_dims * ffn_ratio
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, ffn_dims),
                nn.GELU(),
                nn.Linear(ffn_dims, embed_dims))
            for _ in range(num_levels)
        ])
        self.norm2 = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_levels)
        ])
        self.sim_scale = nn.Parameter(torch.full((num_levels,), 5.0))
        self.sim_bias = nn.Parameter(torch.full((num_levels,), 1.0))
        self.level_logits = nn.Parameter(torch.zeros(num_levels))

    @staticmethod
    def _bounds(length: int, parts: int) -> list[tuple[int, int]]:
        # Integer linspace also handles feature maps smaller than the grid.
        edges = [round(i * length / parts) for i in range(parts + 1)]
        return [(edges[i], edges[i + 1]) for i in range(parts)]

    def _single_level(self, feature: Tensor, valid: Tensor,
                      level: int) -> Tensor:
        batch, channels, height, width = feature.shape
        prior = feature.new_zeros(batch, height, width)
        y_bounds = self._bounds(height, self.grid_size)
        x_bounds = self._bounds(width, self.grid_size)
        token_id = 0
        for y0, y1 in y_bounds:
            for x0, x1 in x_bounds:
                if y1 <= y0 or x1 <= x0:
                    token_id += 1
                    continue
                pixels = feature[:, :, y0:y1, x0:x1].flatten(2).transpose(1, 2)
                region_valid = valid[:, y0:y1, x0:x1].flatten(1)
                weights = region_valid.to(feature.dtype).unsqueeze(-1)
                pooled = (pixels * weights).sum(1) / weights.sum(1).clamp_min(1)

                # Table 7: apply region positional embedding to BOTH the
                # background token and the corresponding regional image tokens.
                pos = self.position[level, token_id].to(dtype=feature.dtype)
                pixels_pos = pixels + pos.view(1, 1, channels)
                token = pooled + self.token_residual[level, token_id].to(
                    dtype=feature.dtype) + pos.view(1, channels)

                # Region-exclusive attention: keys/values come solely from this
                # region so information cannot leak across the 3x3 partition.
                key_padding = ~region_valid
                all_invalid = key_padding.all(1)
                safe_padding = key_padding.clone()
                safe_padding[all_invalid, 0] = False
                updated, _ = self.attention[level](
                    token[:, None], pixels_pos, pixels_pos,
                    key_padding_mask=safe_padding, need_weights=False)
                token = self.norm1[level](token + updated[:, 0])
                token = self.norm2[level](token + self.ffn[level](token))
                token = torch.where(all_invalid[:, None], pooled, token)

                # Eq. (2): scaled negative cosine similarity bounded in [0, 1]
                # without per-image min-max amplification of pure-background maps.
                similarity = F.cosine_similarity(
                    pixels_pos, token[:, None], dim=-1, eps=self.eps)
                scale = self.sim_scale[level].float().clamp(1.0, 20.0)
                bias = self.sim_bias[level].float().clamp(-10.0, 10.0)
                region_prior = torch.sigmoid(
                    scale * (-similarity.float()) + bias).to(dtype=feature.dtype)
                region_prior = region_prior.masked_fill(~region_valid, 0.0)
                prior[:, y0:y1, x0:x1] = region_prior.view(
                    batch, y1 - y0, x1 - x0)
                token_id += 1

        return prior.masked_fill(~valid, 0.0)

    def forward(self, features: Sequence[Tensor],
                valid_masks: Optional[Sequence[Tensor]] = None
                ) -> tuple[Tensor, tuple[Tensor, ...]]:
        if not features or len(features) > self.num_levels:
            raise ValueError('features must contain 1..num_levels tensors')
        masks = valid_masks or tuple(
            torch.ones(x.shape[0], x.shape[2], x.shape[3],
                       dtype=torch.bool, device=x.device) for x in features)
        if len(masks) != len(features):
            raise ValueError('valid_masks and features must have equal length')
        priors = tuple(self._single_level(x, mask.bool(), i)
                       for i, (x, mask) in enumerate(zip(features, masks)))
        output_size = priors[0].shape[-2:]
        resized = torch.stack([
            F.interpolate(p[:, None], output_size, mode='bilinear',
                          align_corners=False)[:, 0] for p in priors
        ], dim=1)
        weights = self.level_logits[:len(priors)].softmax(0)
        fused = (resized * weights[None, :, None, None]).sum(1)
        target_valid = masks[0].bool()
        return fused.masked_fill(~target_valid, 0.0), priors


class GaussianBoxTarget(nn.Module):
    """Rasterize xyxy boxes into anisotropic Gaussian responses (Eq. 3)."""

    def __init__(self, sigma_divisor: float = 6.0, compose: str = 'sum_clamp',
                 eps: float = 1e-6) -> None:
        super().__init__()
        if compose not in {'sum_clamp', 'max'}:
            raise ValueError("compose must be 'sum_clamp' or 'max'")
        self.sigma_divisor = sigma_divisor
        self.compose = compose
        self.eps = eps

    def forward(self, boxes: Sequence[Tensor], image_shapes: Sequence[tuple[int, int]],
                output_size: tuple[int, int], dtype: torch.dtype | None = None,
                device: torch.device | None = None) -> Tensor:
        if len(boxes) != len(image_shapes):
            raise ValueError('boxes and image_shapes must have equal length')
        if boxes:
            device = device or boxes[0].device
            dtype = dtype or boxes[0].dtype
        device = device or torch.device('cpu')
        dtype = dtype or torch.float32
        out_h, out_w = output_size
        yy, xx = torch.meshgrid(
            torch.arange(out_h, device=device, dtype=dtype) + 0.5,
            torch.arange(out_w, device=device, dtype=dtype) + 0.5,
            indexing='ij')
        results = []
        for sample_boxes, (image_h, image_w) in zip(boxes, image_shapes):
            sample_boxes = sample_boxes.to(device=device, dtype=dtype)
            if sample_boxes.numel() == 0:
                results.append(torch.zeros(out_h, out_w, device=device, dtype=dtype))
                continue
            scale_x, scale_y = out_w / image_w, out_h / image_h
            x1, y1, x2, y2 = sample_boxes.unbind(-1)
            cx = (x1 + x2) * 0.5 * scale_x
            cy = (y1 + y2) * 0.5 * scale_y
            sx = ((x2 - x1) * scale_x / self.sigma_divisor).clamp_min(self.eps)
            sy = ((y2 - y1) * scale_y / self.sigma_divisor).clamp_min(self.eps)
            exponent = ((xx[None] - cx[:, None, None]) / sx[:, None, None]).square()
            exponent += ((yy[None] - cy[:, None, None]) / sy[:, None, None]).square()
            gaussians = torch.exp(-0.5 * exponent)
            if self.compose == 'sum_clamp':
                results.append(gaussians.sum(0).clamp(0.0, 1.0))
            else:
                results.append(gaussians.amax(0))
        return torch.stack(results) if results else torch.empty(
            0, out_h, out_w, device=device, dtype=dtype)


class PriorMapLoss(nn.Module):
    """Masked mean squared error for single-scale or multi-scale prior maps (Eq. 4)."""

    def __init__(self, pos_weight: float = 0.0, dice_weight: float = 0.0,
                 eps: float = 1e-6) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.dice_weight = float(dice_weight)
        self.eps = float(eps)

    def forward(self, prediction: Tensor, target: Tensor,
                valid_mask: Optional[Tensor] = None) -> Tensor:
        if prediction.shape != target.shape:
            raise ValueError('prediction and target shapes must match')
        sq = (prediction - target).square()
        if self.pos_weight > 0.0:
            sq = sq * (1.0 + self.pos_weight * target)
        if valid_mask is None:
            loss = sq.mean()
        else:
            weights = valid_mask.to(sq.dtype)
            loss = (sq * weights).sum() / weights.sum().clamp_min(1)
        if self.dice_weight > 0.0:
            p = prediction.float()
            t = target.float()
            if valid_mask is not None:
                m = valid_mask.to(dtype=torch.float32)
                p, t = p * m, t * m
            inter = (p * t).sum()
            denom = p.sum() + t.sum() + self.eps
            dice_loss = 1.0 - (2.0 * inter + self.eps) / denom
            loss = loss + self.dice_weight * dice_loss.to(dtype=loss.dtype)
        return loss

    def forward_multiscale(
            self,
            level_priors: Sequence[Tensor],
            boxes: Sequence[Tensor],
            image_shapes: Sequence[tuple[int, int]],
            valid_masks: Optional[Sequence[Tensor]],
            gaussian_target: GaussianBoxTarget,
            fused_prior: Optional[Tensor] = None) -> Tensor:
        if not level_priors:
            raise ValueError('level_priors must be non-empty')
        total = level_priors[0].new_tensor(0.0)
        for index, prior_i in enumerate(level_priors):
            target_i = gaussian_target(
                boxes, image_shapes, prior_i.shape[-2:],
                dtype=prior_i.dtype, device=prior_i.device)
            mask_i = valid_masks[index] if valid_masks is not None else None
            total = total + self.forward(prior_i, target_i, mask_i)
        level_loss = total / len(level_priors)
        if fused_prior is not None:
            fused_target = gaussian_target(
                boxes, image_shapes, fused_prior.shape[-2:],
                dtype=fused_prior.dtype, device=fused_prior.device)
            fused_mask = valid_masks[0] if valid_masks is not None else None
            fused_loss = self.forward(fused_prior, fused_target, fused_mask)
            return 0.5 * level_loss + 0.5 * fused_loss
        return level_loss
