"""Prior-map proposal extraction (Alg. 2), standalone refiner, and pseudo filtering."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torchvision.ops import batched_nms

from .text_embeddings import MGLProjection


def _cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    half_w, half_h = w * 0.5, h * 0.5
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), -1)


class PriorBoxExtractor:
    """Non-differentiable implementation of SOAR Algorithm 2."""

    def __init__(self, blur_kernel: int = 5, gamma: float = .7,
                 min_area: int = 4, max_boxes: int = 100,
                 center_noise_range: tuple[float, float] = (-1.0, 1.0),
                 size_noise_range: tuple[float, float] = (0.5, 1.5),
                 num_noise_groups: int = 2,
                 fallback: str = 'empty', seed: int = 0,
                 deterministic_per_call: bool = True) -> None:
        if blur_kernel % 2 != 1:
            raise ValueError('blur_kernel must be odd')
        if fallback not in {'empty', 'full'}:
            raise ValueError("fallback must be 'empty' or 'full'")
        if num_noise_groups < 1:
            raise ValueError('num_noise_groups must be >= 1')
        self.blur_kernel = blur_kernel
        self.gamma = gamma
        self.min_area = min_area
        self.max_boxes = max_boxes
        self.center_noise_range = center_noise_range
        self.size_noise_range = size_noise_range
        self.num_noise_groups = num_noise_groups
        self.fallback = fallback
        self.seed = seed
        self.deterministic_per_call = deterministic_per_call
        self._call_count = 0

    def _extract_one(self, prior: np.ndarray, sample_seed: int,
                     num_groups: int | None = None) -> np.ndarray:
        prior = np.nan_to_num(prior, nan=0., posinf=1., neginf=0.)
        prior = np.clip(prior, 0, 1)
        image = np.round(prior * 255).astype(np.uint8)
        image = cv2.GaussianBlur(image, (self.blur_kernel, self.blur_kernel), 0)
        corrected = np.round(
            (image.astype(np.float32) / 255) ** self.gamma * 255).astype(np.uint8)
        if corrected.min() == corrected.max():
            components = []
        else:
            _, binary = cv2.threshold(corrected, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            components = [tuple(map(int, stats[i])) for i in range(1, count)
                          if int(stats[i, cv2.CC_STAT_AREA]) >= self.min_area]
        components.sort(key=lambda item: item[4], reverse=True)
        components = components[:self.max_boxes]
        height, width = prior.shape
        if not components and self.fallback == 'full':
            components = [(0, 0, width, height, width * height)]
        groups = self.num_noise_groups if num_groups is None else num_groups
        rng = np.random.default_rng(sample_seed)
        c_lo, c_hi = self.center_noise_range
        s_lo, s_hi = self.size_noise_range
        boxes = []
        for _ in range(groups):
            for x, y, box_w, box_h, _ in components:
                cx, cy = x + box_w / 2.0, y + box_h / 2.0
                # Algorithm 2 lines 11-14:
                # dx, dy ~ U(-1, 1); cx' = cx + dx * w/2, cy' = cy + dy * h/2
                # dw, dh ~ U(0.5, 1.5); w' = w * dw, h' = h * dh
                dx = rng.uniform(c_lo, c_hi)
                dy = rng.uniform(c_lo, c_hi)
                dw = rng.uniform(s_lo, s_hi)
                dh = rng.uniform(s_lo, s_hi)
                ncx = cx + dx * box_w * 0.5
                ncy = cy + dy * box_h * 0.5
                nw = float(np.clip(box_w * dw, 1.0, width))
                nh = float(np.clip(box_h * dh, 1.0, height))
                ncx = float(np.clip(ncx, nw * 0.5, width - nw * 0.5))
                ncy = float(np.clip(ncy, nh * 0.5, height - nh * 0.5))
                boxes.append((ncx / width, ncy / height, nw / width, nh / height))
        if len(boxes) > self.max_boxes:
            boxes = boxes[:self.max_boxes]
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

    @torch.no_grad()
    def __call__(self, prior: Tensor, seed: int | None = None,
                 fallback: str | None = None) -> list[Tensor]:
        if prior.ndim != 3:
            raise ValueError('prior must have shape [B,H,W]')
        old_fallback = self.fallback
        if fallback is not None:
            self.fallback = fallback
        try:
            if seed is not None:
                base_seed = seed
            elif self.deterministic_per_call:
                base_seed = self.seed
            else:
                base_seed = self.seed + self._call_count * 1009
                self._call_count += 1
            arrays = prior.detach().float().cpu().numpy()
            return [torch.from_numpy(
                self._extract_one(x, base_seed + i)).to(prior.device)
                for i, x in enumerate(arrays)]
        finally:
            self.fallback = old_fallback


class PriorQueryRefiner(nn.Module):
    """Standalone cross-attention refiner (kept for component unit tests).

    The main SOARDINO detector reuses the shared DINO deformable decoder as the
    Refiner (Fig. 1-2, Eq. 11). This module supports optional open-vocabulary
    MGL cosine classification.
    """

    def __init__(self, embed_dims: int = 256, text_dims: int = 1024,
                 num_classes: int = 20, num_heads: int = 8,
                 ffn_dims: int = 1024, use_open_vocab: bool = False) -> None:
        super().__init__()
        self.use_open_vocab = use_open_vocab
        self.box_encoder = nn.Sequential(nn.Linear(4, embed_dims), nn.ReLU(),
                                         nn.Linear(embed_dims, embed_dims))
        self.content_encoder = nn.Linear(text_dims, embed_dims)
        self.attention = nn.MultiheadAttention(
            embed_dims, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(nn.Linear(embed_dims, ffn_dims), nn.ReLU(),
                                 nn.Linear(ffn_dims, embed_dims))
        self.norm2 = nn.LayerNorm(embed_dims)
        if use_open_vocab:
            init_emb = torch.randn(num_classes, text_dims)
            self.classifier = MGLProjection(embed_dims, init_emb)
        else:
            self.classifier = nn.Linear(embed_dims, num_classes)
        self.box_regressor = nn.Sequential(nn.Linear(embed_dims, embed_dims),
                                           nn.ReLU(), nn.Linear(embed_dims, 4))

    def forward(self, prior_boxes: Tensor, proposal_queries: Tensor,
                text_embeddings: Tensor,
                proposal_padding_mask: Tensor | None = None
                ) -> tuple[Tensor, Tensor, Tensor]:
        if prior_boxes.ndim != 3 or prior_boxes.shape[-1] != 4:
            raise ValueError('prior_boxes must have shape [B,K,4]')
        if text_embeddings.ndim == 2:
            content = text_embeddings.mean(0, keepdim=True)
            content = content.expand(prior_boxes.shape[0], -1)
        elif text_embeddings.ndim == 3:
            content = text_embeddings.mean(1)
        else:
            raise ValueError('text_embeddings must have shape [C,D] or [B,C,D]')
        query = self.box_encoder(prior_boxes) + self.content_encoder(content)[:, None]
        attended, _ = self.attention(
            query, proposal_queries, proposal_queries,
            key_padding_mask=proposal_padding_mask, need_weights=False)
        hidden = self.norm1(query + attended)
        hidden = self.norm2(hidden + self.ffn(hidden))
        if self.use_open_vocab:
            logits = self.classifier(hidden, text_embeddings)
        else:
            logits = self.classifier(hidden)
        # Refine in inverse-sigmoid space, as in DETR-family box heads.
        inverse = torch.logit(prior_boxes.clamp(1e-4, 1 - 1e-4))
        boxes = torch.sigmoid(inverse + self.box_regressor(hidden))
        return logits, boxes, hidden


@torch.no_grad()
def filter_pseudo_instances(logits: Tensor, boxes: Tensor,
                            score_threshold: float = .5,
                            min_size: float = .005,
                            topk: int = 100,
                            nms_threshold: float | None = 0.5
                            ) -> list[dict[str, Tensor]]:
    """Detach, threshold, NMS-deduplicate, and cap normalized cxcywh predictions."""
    scores, labels = logits.detach().sigmoid().max(-1)
    boxes = boxes.detach()
    outputs = []
    for sample_scores, sample_labels, sample_boxes in zip(scores, labels, boxes):
        keep = ((sample_scores >= score_threshold)
                & (sample_boxes[:, 2:].amin(-1) >= min_size))
        selected_scores = sample_scores[keep]
        selected_labels = sample_labels[keep]
        selected_boxes = sample_boxes[keep]
        if nms_threshold is not None and selected_boxes.numel() > 0:
            xyxy = _cxcywh_to_xyxy(selected_boxes).clamp(0.0, 1.0)
            nms_keep = batched_nms(
                xyxy, selected_scores, selected_labels, nms_threshold)
            selected_scores = selected_scores[nms_keep]
            selected_labels = selected_labels[nms_keep]
            selected_boxes = selected_boxes[nms_keep]
        if selected_scores.numel() > topk:
            order = selected_scores.topk(topk).indices
            selected_scores = selected_scores[order]
            selected_labels = selected_labels[order]
            selected_boxes = selected_boxes[order]
        outputs.append(dict(boxes=selected_boxes, labels=selected_labels,
                            scores=selected_scores))
    return outputs
