"""Open-vocabulary DINO head with MGL cosine classification and Refiner loss."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from mmdet.models.dense_heads.dino_head import DINOHead
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_overlaps
from mmdet.utils import InstanceList
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn

from .text_embeddings import MGLProjection


class UnseenMaskedFocalLoss(nn.Module):
    """Wrap a classification loss and mask unseen classes when enabled.

    The wrapper adds no learnable parameters, so it does not alter any
    ``state_dict`` keys of the wrapped loss.
    """

    def __init__(self, base_loss: nn.Module) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.unseen_indices: list[int] = []
        self.mask_unseen: bool = False

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_loss, name)

    def set_unseen_indices(self, indices: Sequence[int]) -> None:
        self.unseen_indices = sorted({int(i) for i in indices})

    def set_mask_unseen(self, enabled: bool) -> None:
        self.mask_unseen = bool(enabled)

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                *args,
                **kwargs) -> Tensor:
        if self.mask_unseen and self.unseen_indices and pred.ndim == 2:
            if weight is None:
                w = torch.ones_like(pred)
            elif weight.ndim == 1:
                w = weight[:, None].expand_as(pred).clone()
            else:
                w = weight.clone()
            num_classes = pred.shape[1]
            valid_idx = [
                i for i in self.unseen_indices if 0 <= i < num_classes
            ]
            if valid_idx:
                w[:, valid_idx] = 0.0
            return self.base_loss(pred, target, w, *args, **kwargs)
        return self.base_loss(pred, target, weight, *args, **kwargs)


@MODELS.register_module()
class SOARDINOHead(DINOHead):
    """DINOHead with open-vocabulary MGL cosine classifiers and Refiner loss.

    Also fixes MMDet 3.3.0's DINOHead.split_outputs bug when dn_meta is
    None (e.g. during Stage-1 Refiner replacement or Stage-2 unlabeled loss).
    """

    def __init__(self,
                 *args,
                 text_dims: int = 1024,
                 learnable_logit_scale: bool = True,
                 initial_temperature: float = 0.07,
                 use_open_vocab_cls: bool = True,
                 init_text_embeddings: Optional[Tensor] = None,
                 **kwargs) -> None:
        self.text_dims = text_dims
        self.learnable_logit_scale = learnable_logit_scale
        self.initial_temperature = initial_temperature
        self.use_open_vocab_cls = use_open_vocab_cls
        self._init_text_embeddings = init_text_embeddings
        super().__init__(*args, **kwargs)
        self.loss_cls = UnseenMaskedFocalLoss(self.loss_cls)

    def set_unseen_class_indices(self, indices: Sequence[int]) -> None:
        if isinstance(self.loss_cls, UnseenMaskedFocalLoss):
            self.loss_cls.set_unseen_indices(indices)

    def set_mask_unseen(self, enabled: bool) -> None:
        if isinstance(self.loss_cls, UnseenMaskedFocalLoss):
            self.loss_cls.set_mask_unseen(enabled)

    def _init_layers(self) -> None:
        super()._init_layers()
        if not self.use_open_vocab_cls:
            return
        if self._init_text_embeddings is not None:
            init_emb = self._init_text_embeddings.float()
            self.text_dims = int(init_emb.shape[1])
        else:
            generator = torch.Generator().manual_seed(0)
            init_emb = torch.randn(
                self.num_classes, self.text_dims, generator=generator)
        fc_cls = MGLProjection(
            visual_dims=self.embed_dims,
            embeddings=init_emb,
            learnable_logit_scale=self.learnable_logit_scale,
            initial_temperature=self.initial_temperature,
            use_bias=True)
        if self.share_pred_layer:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(self.num_pred_layer)])
        else:
            self.cls_branches = nn.ModuleList(
                [copy.deepcopy(fc_cls) for _ in range(self.num_pred_layer)])

    @torch.no_grad()
    def set_text_embeddings(self, embeddings: Tensor) -> None:
        """Swap open-vocabulary class embeddings across all cls branches."""
        if not self.use_open_vocab_cls:
            raise RuntimeError(
                'set_text_embeddings requires use_open_vocab_cls=True')
        if embeddings.ndim != 2:
            raise ValueError('embeddings must have shape [num_classes, text_dims]')
        for branch in self.cls_branches:
            if isinstance(branch, MGLProjection):
                branch.set_text_embeddings(embeddings)
        self.num_classes = int(embeddings.shape[0])
        self.cls_out_channels = (
            self.num_classes if self.loss_cls.use_sigmoid
            else self.num_classes + 1)

    @staticmethod
    def split_outputs(all_layers_cls_scores: Tensor,
                      all_layers_bbox_preds: Tensor,
                      dn_meta: Optional[Dict[str, int]]) -> Tuple[Tensor]:
        """Safe split_outputs that handles dn_meta is None."""
        if dn_meta is None:
            return (all_layers_cls_scores, all_layers_bbox_preds, None, None)
        num_denoising_queries = dn_meta['num_denoising_queries']
        all_layers_denoising_cls_scores =             all_layers_cls_scores[:, :, :num_denoising_queries, :]
        all_layers_denoising_bbox_preds =             all_layers_bbox_preds[:, :, :num_denoising_queries, :]
        all_layers_matching_cls_scores =             all_layers_cls_scores[:, :, num_denoising_queries:, :]
        all_layers_matching_bbox_preds =             all_layers_bbox_preds[:, :, num_denoising_queries:, :]
        return (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds)

    def _loss_refiner_single(
            self,
            cls_scores: Tensor,
            bbox_preds: Tensor,
            batch_gt_instances: InstanceList,
            batch_img_metas: Sequence[dict],
            valid_masks: Optional[Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        zero = cls_scores.sum() * 0.0
        loss_cls, loss_bbox, loss_iou = zero, zero, zero
        total_pos = 0
        for sample_index, (gt_instances, img_meta) in enumerate(
                zip(batch_gt_instances, batch_img_metas)):
            if valid_masks is not None:
                keep = valid_masks[sample_index]
                pred_logits = cls_scores[sample_index, keep]
                pred_boxes = bbox_preds[sample_index, keep]
            else:
                pred_logits = cls_scores[sample_index]
                pred_boxes = bbox_preds[sample_index]
            if pred_logits.shape[0] == 0:
                continue
            gt_boxes = gt_instances.bboxes
            if hasattr(gt_boxes, 'tensor'):
                gt_boxes = gt_boxes.tensor
            gt_labels = gt_instances.labels
            image_h, image_w = img_meta['img_shape'][:2]
            factor = gt_boxes.new_tensor([image_w, image_h, image_w, image_h])
            gt_xyxy = (gt_boxes / factor).clamp(0.0, 1.0)
            gt_cxcywh = torch.cat(
                ((gt_xyxy[:, :2] + gt_xyxy[:, 2:]) * 0.5,
                 (gt_xyxy[:, 2:] - gt_xyxy[:, :2]).clamp_min(1e-6)), dim=-1)

            targets_cls = pred_logits.new_full(
                (pred_logits.shape[0],), self.num_classes, dtype=torch.long)
            label_weights = pred_logits.new_ones(pred_logits.shape[0])

            if len(gt_boxes) > 0:
                with torch.no_grad():
                    cls_cost = -pred_logits.sigmoid()[:, gt_labels]
                    bbox_cost = torch.cdist(pred_boxes, gt_cxcywh, p=1)
                    iou_cost = -bbox_overlaps(
                        bbox_cxcywh_to_xyxy(pred_boxes), gt_xyxy, mode='giou')
                    cost = (2.0 * cls_cost + 5.0 * bbox_cost + 2.0 * iou_cost)
                    cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4)
                    rows, cols = linear_sum_assignment(cost.cpu().numpy())
                    rows = torch.as_tensor(rows, device=pred_logits.device,
                                           dtype=torch.long)
                    cols = torch.as_tensor(cols, device=pred_logits.device,
                                           dtype=torch.long)
                targets_cls[rows] = gt_labels[cols]
                matched_pred = pred_boxes[rows]
                matched_gt = gt_cxcywh[cols]
                loss_bbox = loss_bbox + self.loss_bbox(
                    matched_pred, matched_gt, reduction_override='sum')
                loss_iou = loss_iou + self.loss_iou(
                    bbox_cxcywh_to_xyxy(matched_pred),
                    bbox_cxcywh_to_xyxy(matched_gt),
                    reduction_override='sum')
                total_pos += int(rows.numel())

            loss_cls = loss_cls + self.loss_cls(
                pred_logits, targets_cls, label_weights,
                reduction_override='sum')

        normalizer = max(total_pos, 1)
        return (loss_cls / normalizer,
                loss_bbox / normalizer,
                loss_iou / normalizer)

    def loss_refiner(self,
                     hidden_states: Tensor,
                     references: List[Tensor],
                     batch_gt_instances: InstanceList,
                     batch_img_metas: Sequence[dict],
                     valid_masks: Optional[Tensor] = None,
                     weight: float = 1.0) -> Dict[str, Tensor]:
        """Compute Hungarian-matched Refiner loss across decoder layers (Eq. 14)."""
        all_cls_scores, all_bbox_preds = self(hidden_states, references)
        num_layers = all_cls_scores.shape[0]
        losses: Dict[str, Tensor] = {}
        for lid in range(num_layers):
            l_cls, l_bbox, l_iou = self._loss_refiner_single(
                all_cls_scores[lid], all_bbox_preds[lid],
                batch_gt_instances, batch_img_metas, valid_masks)
            if lid == num_layers - 1:
                losses['refiner.loss_cls'] = weight * l_cls
                losses['refiner.loss_bbox'] = weight * l_bbox
                losses['refiner.loss_iou'] = weight * l_iou
            else:
                losses[f'refiner.d{lid}.loss_cls'] = weight * l_cls
                losses[f'refiner.d{lid}.loss_bbox'] = weight * l_bbox
                losses[f'refiner.d{lid}.loss_iou'] = weight * l_iou
        return losses
