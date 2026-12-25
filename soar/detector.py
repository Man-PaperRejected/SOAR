"""Paper-faithful MMDetection integration for SOAR (AAAI-26).

Key design points matching the SOAR paper:
1. Dynamic Background Representation (DBR) on multi-scale features with
   3x3 regional GAP tokens + regional Pos on BOTH bg and image tokens (Table 7),
   supervised by multi-scale Gaussian box response L2 loss L_pm (Eq. 3-4).
2. Prior-Aware Query Selector (PAQS, Eq. 5-7) picks top-K encoder proposals
   closest to foreground prior peaks.
3. Image-conditioned proposal features (output_memory[topk]) combined with
   query_embedding enter the bidirectional Language-Aware Query Enhancer
   (LAQE, Eq. 8-9) to produce Q_DAQE.
4. Refiner reuses the SHARED DINO deformable decoder weights (Fig. 1-2, Eq. 11)
   with prior-extracted noisy boxes Q_pos^rf (Alg. 2) and GAP(T) content queries
   Q_content^rf (Eq. 10), attending to Q_DAQE while blocked from leaking into
   matching queries.
5. Stage-1 probabilistically replaces CDN with Refiner (Eq. 13-15); Stage-2
   runs a single backbone/encoder pass per unlabeled image, generates detached
   open-vocab NMS-filtered pseudo-labels via the shared Refiner, and supervises
   the main decoder predictions WITHOUT CDN on unlabeled data (Eq. 12, 16).
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.distributed
import torch.nn as nn
from mmdet.models.detectors.dino import DINO
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmengine.structures import InstanceData
from torch import Tensor

from .head import SOARDINOHead
from .prior import GaussianBoxTarget, PriorMapLoss, RegionalBackgroundPrior
from .query_enhancer import LanguageAwareQueryEnhancer, PriorAwareQuerySelector
from .refiner import PriorBoxExtractor, filter_pseudo_instances
from .text_embeddings import (deterministic_debug_embeddings,
                              load_embedding_bundle, load_label_spec)


@MODELS.register_module()
class SOARDINO(DINO):
    """SOAR open-vocabulary semi-supervised detector built on MMDet DINO."""

    def __init__(self, *args, soar_cfg: dict | None = None, **kwargs) -> None:
        cfg = dict(soar_cfg or {})
        # Resolve MGL embeddings before super().__init__() so SOARDINOHead can
        # be initialized with the exact embedding dimension and vocabulary.
        label_path = cfg.get('label_spec')
        if label_path is None:
            label_path = Path(__file__).resolve().parents[1] / 'resources' /                 'multigranular_labels.json'
        labels = load_label_spec(label_path)
        class_names = cfg.get('class_names') or [item['name'] for item in labels]
        embedding_path = cfg.get('embedding_path')
        self.embedding_metadata: dict = {}
        if embedding_path is not None and Path(embedding_path).is_file():
            embeddings, self.embedding_metadata = load_embedding_bundle(
                embedding_path, expected_names=class_names)
            text_dims = int(embeddings.shape[1])
        else:
            text_dims = int(cfg.get('text_dims', 1024))
            embeddings = deterministic_debug_embeddings(
                labels, text_dims, cfg.get('text_seed', 0),
                aggregation=cfg.get('mgl_aggregation', 'weighted'),
                ori_weight=cfg.get('mgl_ori_weight', 0.5))
            self.embedding_metadata = {
                'debug': True,
                'reason': 'embedding_path not provided or missing',
            }

        # Ensure SOARDINOHead picks up the resolved text embedding dim.
        bbox_head = kwargs.get('bbox_head')
        if isinstance(bbox_head, dict) and bbox_head.get('type') == 'SOARDINOHead':
            bbox_head = dict(bbox_head)
            bbox_head.setdefault('text_dims', text_dims)
            bbox_head.setdefault('init_text_embeddings', embeddings)
            kwargs['bbox_head'] = bbox_head

        super().__init__(*args, **kwargs)

        self.prior_weight = cfg.get('prior_weight', 1.0)
        self.use_dbr = bool(cfg.get('use_dbr', True))
        self.use_paqs = cfg.get('use_paqs', True)
        self.use_laqe = cfg.get('use_laqe', True)
        self.refiner_weight = cfg.get('refiner_weight', 1.0)
        self.refiner_replace_prob = float(cfg.get('refiner_replace_prob', 0.5))
        self.unsup_weight = cfg.get('unsup_weight', 1.0)
        self.pseudo_score_threshold = cfg.get('pseudo_score_threshold', 0.5)
        self.pseudo_min_size = cfg.get('pseudo_min_size', 0.005)
        self.pseudo_topk = cfg.get('pseudo_topk', 50)
        self.pseudo_nms_threshold = cfg.get('pseudo_nms_threshold', 0.5)
        self.use_precomputed_pseudo = bool(cfg.get('use_precomputed_pseudo', False))
        self.merge_online_refiner_pseudo = bool(
            cfg.get('merge_online_refiner_pseudo', True))
        self.text_dims = text_dims

        self.register_buffer('mgl_embeddings', embeddings.float(), persistent=True)
        self.mask_unseen_in_labeled = bool(cfg.get('mask_unseen_in_labeled', False))
        novel_classes = cfg.get('novel_classes', None)
        if isinstance(self.bbox_head, SOARDINOHead) and self.bbox_head.use_open_vocab_cls:
            self.bbox_head.set_text_embeddings(self.mgl_embeddings)
        if isinstance(self.bbox_head, SOARDINOHead) and novel_classes:
            name_list = list(class_names)
            unseen_indices = [name_list.index(c) for c in novel_classes if c in name_list]
            self.bbox_head.set_unseen_class_indices(unseen_indices)

        self.background_prior = (
            RegionalBackgroundPrior(
                embed_dims=self.embed_dims,
                num_heads=cfg.get('prior_num_heads', 8),
                grid_size=cfg.get('prior_grid_size', 3),
                num_levels=self.num_feature_levels)
            if self.use_dbr else None)
        self.gaussian_target = GaussianBoxTarget(
            sigma_divisor=cfg.get('sigma_divisor', 6.0),
            compose=cfg.get('gaussian_compose', 'sum_clamp'))
        self.prior_loss = PriorMapLoss(
            pos_weight=cfg.get('prior_pos_weight', 0.0),
            dice_weight=cfg.get('prior_dice_weight', 0.0))

        self.query_selector = PriorAwareQuerySelector(
            alpha=cfg.get('paqs_alpha', 1.0),
            peak_threshold=cfg.get('peak_threshold', 0.2),
            peak_kernel=cfg.get('peak_kernel', 3),
            max_peaks=cfg.get('max_peaks', 100),
            selection_mode=cfg.get('paqs_mode', 'distance'))
        self.enc_query_norm = nn.LayerNorm(self.embed_dims)
        self.laqe = LanguageAwareQueryEnhancer(
            visual_dims=self.embed_dims,
            text_dims=text_dims,
            num_heads=cfg.get('laqe_num_heads', 8),
            ffn_dims=cfg.get('laqe_ffn_dims', self.embed_dims * 4),
            dropout=cfg.get('laqe_dropout', 0.0),
            enabled=self.use_laqe)
        # Eq. (10): project GAP(text_embeddings) into Refiner content queries.
        self.refiner_text_proj = nn.Linear(text_dims, self.embed_dims)
        self.prior_box_extractor = PriorBoxExtractor(
            blur_kernel=cfg.get('extractor_blur_kernel', 5),
            gamma=cfg.get('extractor_gamma', 0.7),
            min_area=cfg.get('extractor_min_area', 4),
            max_boxes=cfg.get('extractor_max_boxes', 40),
            center_noise_range=tuple(
                cfg.get('extractor_center_noise_range', (-1.0, 1.0))),
            size_noise_range=tuple(
                cfg.get('extractor_size_noise_range', (0.5, 1.5))),
            num_noise_groups=cfg.get('extractor_num_noise_groups', 2),
            fallback=cfg.get('extractor_fallback', 'empty'),
            seed=cfg.get('extractor_seed', 0),
            deterministic_per_call=cfg.get('extractor_deterministic', False))

        self._soar_prior: Optional[Tensor] = None
        self._soar_level_priors: Optional[Tuple[Tensor, ...]] = None
        self._soar_valid_masks: Optional[list[Tensor]] = None
        self._soar_proposal_queries: Optional[Tensor] = None

    @torch.no_grad()
    def set_text_embeddings(self, embeddings: Tensor) -> None:
        """Dynamically swap open-vocabulary class embeddings for eval/inference."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.text_dims:
            raise ValueError(
                f'expected embeddings [C, {self.text_dims}], '
                f'got {tuple(embeddings.shape)}')
        normalized = torch.nn.functional.normalize(
            embeddings.to(device=self.mgl_embeddings.device,
                          dtype=self.mgl_embeddings.dtype), dim=-1)
        self.mgl_embeddings = normalized
        if isinstance(self.bbox_head, SOARDINOHead) and self.bbox_head.use_open_vocab_cls:
            self.bbox_head.set_text_embeddings(normalized)

    @staticmethod
    def _valid_masks(img_feats: Tuple[Tensor],
                     batch_data_samples) -> list[Tensor]:
        masks = []
        input_h, input_w = batch_data_samples[0].batch_input_shape
        for feature in img_feats:
            batch, _, height, width = feature.shape
            mask = torch.zeros(batch, height, width, dtype=torch.bool,
                               device=feature.device)
            for index, sample in enumerate(batch_data_samples):
                image_h, image_w = sample.img_shape[:2]
                valid_h = max(1, min(height, round(image_h / input_h * height)))
                valid_w = max(1, min(width, round(image_w / input_w * width)))
                mask[index, :valid_h, :valid_w] = True
            masks.append(mask)
        return masks

    @staticmethod
    def _build_refiner_attn_mask(num_rf: int, num_matching: int,
                                 device: torch.device) -> Tensor:
        """Attention mask for shared decoder acting as Refiner (Eq. 11).

        True entries are BLOCKED:
        - Matching queries cannot attend to Refiner queries (no leakage).
        - Refiner queries attend to BOTH themselves and Q_DAQE matching queries
          (serving as K, V = Q_DAQE).
        """
        total = num_rf + num_matching
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[num_rf:, :num_rf] = True
        return mask

    def _build_refiner_queries(
            self,
            fused_prior: Tensor,
            text_embeddings: Tensor,
            fallback: str = 'empty'
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Extract noisy prior boxes (Alg. 2) and build Q_RF = [Q_content, Q_pos]."""
        extracted = self.prior_box_extractor(fused_prior, fallback=fallback)
        max_boxes = max((len(boxes) for boxes in extracted), default=0)
        if max_boxes == 0:
            return None, None, None
        batch_size = len(extracted)
        device = fused_prior.device
        dtype = fused_prior.dtype
        q_pos = fused_prior.new_tensor([0.5, 0.5, 1.0, 1.0]).view(1, 1, 4)
        q_pos = q_pos.repeat(batch_size, max_boxes, 1)
        valid_mask = torch.zeros(
            (batch_size, max_boxes), dtype=torch.bool, device=device)
        for index, boxes in enumerate(extracted):
            if len(boxes) > 0:
                q_pos[index, :len(boxes)] = boxes.to(dtype=dtype)
                valid_mask[index, :len(boxes)] = True
        # Eq. (10): Q_content^rf = GAP(T).repeat(K_rf)
        gap_text = text_embeddings.mean(dim=0, keepdim=True).to(dtype=dtype)
        q_content = self.refiner_text_proj(gap_text)  # [1, D]
        q_content = q_content.unsqueeze(0).expand(batch_size, max_boxes, -1).contiguous()
        return q_content, q_pos.clamp(1e-4, 1.0 - 1e-4), valid_mask

    def _encode_and_enhance(self, img_feats: Tuple[Tensor],
                            batch_data_samples) -> dict:
        """Run DBR -> Encoder -> PAQS -> image-conditioned LAQE."""
        valid_masks = self._valid_masks(img_feats, batch_data_samples)
        if self.use_dbr and self.background_prior is not None:
            fused_prior, level_priors = self.background_prior(img_feats, valid_masks)
        else:
            fused_prior, level_priors = None, None
        self._soar_prior = fused_prior
        self._soar_level_priors = level_priors
        self._soar_valid_masks = valid_masks

        encoder_inputs, decoder_inputs = self.pre_transformer(
            img_feats, batch_data_samples)
        encoder_outputs = self.forward_encoder(**encoder_inputs)
        memory = encoder_outputs['memory']
        memory_mask = encoder_outputs['memory_mask']
        spatial_shapes = encoder_outputs['spatial_shapes']

        batch_size = memory.shape[0]
        cls_branch = self.bbox_head.cls_branches[self.decoder.num_layers]
        reg_branch = self.bbox_head.reg_branches[self.decoder.num_layers]
        cls_out_features = cls_branch.out_features

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_class = cls_branch(output_memory)
        enc_coord_unact = reg_branch(output_memory) + output_proposals
        objectness = enc_class.max(-1)[0]

        if self.use_paqs and fused_prior is not None:
            topk_indices, _, _ = self.query_selector(
                objectness, enc_coord_unact.sigmoid()[..., :2],
                fused_prior, self.num_queries)
        else:
            topk_indices = objectness.topk(self.num_queries, dim=1).indices

        topk_score = torch.gather(
            enc_class, 1,
            topk_indices.unsqueeze(-1).expand(-1, -1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_coord_unact, 1,
            topk_indices.unsqueeze(-1).expand(-1, -1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_det = topk_coords_unact.detach().sigmoid()

        # FIX P0: Feed IMAGE-CONDITIONED encoder proposal features (not static
        # query_embedding alone) into LAQE so Q_DAQE truly carries visual info.
        topk_memory = torch.gather(
            output_memory, 1,
            topk_indices.unsqueeze(-1).expand(-1, -1, self.embed_dims))
        query = self.enc_query_norm(topk_memory) + self.query_embedding.weight[None]
        q_daqe = self.laqe(query, self.mgl_embeddings)
        self._soar_proposal_queries = q_daqe

        return dict(
            fused_prior=fused_prior,
            level_priors=level_priors,
            valid_masks=valid_masks,
            decoder_inputs=decoder_inputs,
            memory=memory,
            memory_mask=memory_mask,
            spatial_shapes=spatial_shapes,
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            q_daqe=q_daqe,
            topk_coords_det=topk_coords_det,
        )

    def pre_decoder(self, memory: Tensor, memory_mask: Tensor,
                    spatial_shapes: Tensor, batch_data_samples=None):
        """Standard hook used by DINO.predict() / forward_transformer()."""
        cls_branch = self.bbox_head.cls_branches[self.decoder.num_layers]
        reg_branch = self.bbox_head.reg_branches[self.decoder.num_layers]
        cls_out_features = cls_branch.out_features

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_class = cls_branch(output_memory)
        enc_coord_unact = reg_branch(output_memory) + output_proposals
        objectness = enc_class.max(-1)[0]

        if self.use_paqs and self._soar_prior is not None:
            topk_indices, _, _ = self.query_selector(
                objectness, enc_coord_unact.sigmoid()[..., :2],
                self._soar_prior, self.num_queries)
        else:
            topk_indices = objectness.topk(self.num_queries, dim=1).indices

        topk_score = torch.gather(
            enc_class, 1,
            topk_indices.unsqueeze(-1).expand(-1, -1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_coord_unact, 1,
            topk_indices.unsqueeze(-1).expand(-1, -1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_det = topk_coords_unact.detach().sigmoid()

        topk_memory = torch.gather(
            output_memory, 1,
            topk_indices.unsqueeze(-1).expand(-1, -1, self.embed_dims))
        query = self.enc_query_norm(topk_memory) + self.query_embedding.weight[None]
        query = self.laqe(query, self.mgl_embeddings)
        self._soar_proposal_queries = query

        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta =                 self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat(
                [dn_bbox_query.sigmoid(), topk_coords_det], dim=1)
        else:
            reference_points = topk_coords_det
            dn_mask, dn_meta = None, None
        decoder_inputs = dict(
            query=query, memory=memory,
            reference_points=reference_points, dn_mask=dn_mask)
        head_inputs = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else {}
        return decoder_inputs, head_inputs

    def forward_transformer(self, img_feats: Tuple[Tensor],
                            batch_data_samples=None) -> Dict:
        valid_masks = self._valid_masks(img_feats, batch_data_samples)
        if self.use_dbr and self.background_prior is not None:
            self._soar_prior, self._soar_level_priors = self.background_prior(
                img_feats, valid_masks)
        else:
            self._soar_prior, self._soar_level_priors = None, None
        self._soar_valid_masks = valid_masks
        return super().forward_transformer(img_feats, batch_data_samples)

    def _run_shared_decoder(self, query: Tensor, reference_points: Tensor,
                            memory: Tensor, decoder_inputs: dict,
                            dn_mask: Optional[Tensor] = None) -> Dict:
        dec_kwargs = dict(decoder_inputs)
        dec_kwargs.update(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask)
        return self.forward_decoder(**dec_kwargs)

    @staticmethod
    def _samples_with_pseudo(batch_data_samples, pseudo,
                             merge_existing: bool = False,
                             iou_thr: float = 0.5):
        outputs = []
        for sample, instances in zip(batch_data_samples, pseudo):
            output = deepcopy(sample)
            image_h, image_w = sample.img_shape[:2]
            xyxy = bbox_cxcywh_to_xyxy(instances['boxes'].float())
            factor = xyxy.new_tensor([image_w, image_h, image_w, image_h])
            online_boxes = xyxy.clamp(0.0, 1.0) * factor
            online_labels = instances['labels']
            online_scores = instances['scores'].float()

            gt = InstanceData()
            if (merge_existing and hasattr(sample, 'gt_instances')
                    and len(sample.gt_instances) > 0):
                ex = sample.gt_instances
                ex_boxes = ex.bboxes.tensor if hasattr(ex.bboxes, 'tensor') else ex.bboxes
                ex_boxes = ex_boxes.to(device=online_boxes.device, dtype=torch.float32)
                ex_labels = ex.labels.to(device=online_labels.device, dtype=online_labels.dtype)
                ex_scores = (ex.scores.to(device=online_scores.device, dtype=torch.float32)
                             if hasattr(ex, 'scores')
                             else online_scores.new_full((len(ex_boxes),), 1.0))
                if len(online_boxes) > 0 and len(ex_boxes) > 0:
                    from torchvision.ops import box_iou
                    max_iou = box_iou(online_boxes, ex_boxes).amax(dim=1)
                    keep = max_iou < iou_thr
                    online_boxes = online_boxes[keep]
                    online_labels = online_labels[keep]
                    online_scores = online_scores[keep]
                gt.bboxes = torch.cat([ex_boxes, online_boxes], dim=0)
                gt.labels = torch.cat([ex_labels, online_labels], dim=0)
                gt.scores = torch.cat([ex_scores, online_scores], dim=0)
            else:
                # Keep plain xyxy tensors matching CdnQueryGenerator / DINOHead API.
                gt.bboxes = online_boxes
                gt.labels = online_labels
                gt.scores = online_scores
            output.gt_instances = gt
            outputs.append(output)
        return outputs

    def _compute_prior_loss(self, level_priors: Tuple[Tensor, ...],
                            valid_masks: list[Tensor],
                            batch_data_samples,
                            fused_prior: Optional[Tensor] = None) -> Tensor:
        boxes = []
        image_shapes = []
        for sample in batch_data_samples:
            sample_boxes = sample.gt_instances.bboxes
            boxes.append(sample_boxes.tensor if hasattr(sample_boxes, 'tensor')
                         else sample_boxes)
            image_shapes.append(tuple(sample.img_shape[:2]))
        return self.prior_weight * self.prior_loss.forward_multiscale(
            level_priors, boxes, image_shapes, valid_masks,
            self.gaussian_target, fused_prior=fused_prior)

    def _loss_labeled(self, batch_inputs: Tensor, batch_data_samples) -> dict:
        if isinstance(self.bbox_head, SOARDINOHead):
            self.bbox_head.set_mask_unseen(self.mask_unseen_in_labeled)
        try:
            return self._loss_labeled_impl(batch_inputs, batch_data_samples)
        finally:
            if isinstance(self.bbox_head, SOARDINOHead):
                self.bbox_head.set_mask_unseen(False)

    def _loss_labeled_impl(self, batch_inputs: Tensor, batch_data_samples) -> dict:
        img_feats = self.extract_feat(batch_inputs)
        ctx = self._encode_and_enhance(img_feats, batch_data_samples)
        q_daqe = ctx['q_daqe']
        topk_coords_det = ctx['topk_coords_det']
        memory = ctx['memory']
        dec_in = ctx['decoder_inputs']

        # Eq. (4): multi-scale Gaussian prior map supervision (when DBR enabled).
        losses = {}
        if self.use_dbr and ctx['level_priors'] is not None:
            losses['prior.loss_prior'] = self._compute_prior_loss(
                ctx['level_priors'], ctx['valid_masks'], batch_data_samples,
                fused_prior=ctx['fused_prior'])

        # Stage-1 probabilistic replacement of CDN with Refiner (Sec. 3.3).
        # DDP fix: all ranks must agree on whether CDN or Refiner runs on this
        # step, otherwise the two branches diverge and NCCL collectives hang.
        if ctx['fused_prior'] is not None:
            if self.refiner_replace_prob >= 1.0:
                use_refiner = True
            elif self.refiner_replace_prob <= 0.0:
                use_refiner = False
            else:
                flag = torch.tensor(
                    [1 if torch.rand((), device=batch_inputs.device).item()
                     < self.refiner_replace_prob else 0],
                    device=batch_inputs.device, dtype=torch.int64)
                if (torch.distributed.is_available()
                        and torch.distributed.is_initialized()):
                    torch.distributed.broadcast(flag, src=0)
                use_refiner = bool(flag.item())
        else:
            use_refiner = False

        if use_refiner:
            q_content_rf, q_pos_rf, rf_valid = self._build_refiner_queries(
                ctx['fused_prior'], self.mgl_embeddings, fallback='full')
        else:
            q_content_rf = q_pos_rf = rf_valid = None

        if use_refiner and q_content_rf is not None:
            num_rf = q_content_rf.shape[1]
            joint_query = torch.cat([q_content_rf, q_daqe], dim=1)
            joint_refs = torch.cat([q_pos_rf, topk_coords_det], dim=1)
            rf_mask = self._build_refiner_attn_mask(
                num_rf, self.num_queries, batch_inputs.device)
            dec_out = self._run_shared_decoder(
                joint_query, joint_refs, memory, dec_in, dn_mask=rf_mask)
            hidden_all = dec_out['hidden_states']
            refs_all = dec_out['references']

            # Split matching and Refiner outputs from the shared decoder.
            match_hidden = hidden_all[:, :, num_rf:, :]
            match_refs = [r[:, num_rf:, :] for r in refs_all]
            rf_hidden = hidden_all[:, :, :num_rf, :]
            rf_refs = [r[:, :num_rf, :] for r in refs_all]

            # DDP safety when CDN label_embedding is skipped on this step.
            match_hidden = match_hidden + (
                0.0 * self.dn_query_generator.label_embedding.weight.sum())

            sup_losses = self.bbox_head.loss(
                hidden_states=match_hidden,
                references=match_refs,
                enc_outputs_class=ctx['enc_outputs_class'],
                enc_outputs_coord=ctx['enc_outputs_coord'],
                dn_meta=None,
                batch_data_samples=batch_data_samples)
            losses.update({f'sup.{k}': v for k, v in sup_losses.items()})

            batch_gt = [s.gt_instances for s in batch_data_samples]
            batch_meta = [s.metainfo for s in batch_data_samples]
            ref_losses = self.bbox_head.loss_refiner(
                rf_hidden, rf_refs, batch_gt, batch_meta,
                valid_masks=rf_valid, weight=self.refiner_weight)
            losses.update(ref_losses)
        else:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta =                 self.dn_query_generator(batch_data_samples)
            joint_query = torch.cat([dn_label_query, q_daqe], dim=1)
            joint_refs = torch.cat(
                [dn_bbox_query.sigmoid(), topk_coords_det], dim=1)
            dec_out = self._run_shared_decoder(
                joint_query, joint_refs, memory, dec_in, dn_mask=dn_mask)
            sup_losses = self.bbox_head.loss(
                hidden_states=dec_out['hidden_states'],
                references=dec_out['references'],
                enc_outputs_class=ctx['enc_outputs_class'],
                enc_outputs_coord=ctx['enc_outputs_coord'],
                dn_meta=dn_meta,
                batch_data_samples=batch_data_samples)
            losses.update({f'sup.{k}': v for k, v in sup_losses.items()})
            if self.refiner_replace_prob > 0.0:
                losses['refiner.loss_unused'] = (
                    0.0 * self.refiner_text_proj.weight.sum())

        return losses

    def _loss_unlabeled(self, batch_inputs: Tensor, batch_data_samples) -> dict:
        """Stage-2 semi-supervised loss (Eq. 12): single backbone/encoder pass."""
        if isinstance(self.bbox_head, SOARDINOHead):
            self.bbox_head.set_mask_unseen(False)
        img_feats = self.extract_feat(batch_inputs)
        ctx = self._encode_and_enhance(img_feats, batch_data_samples)
        q_daqe = ctx['q_daqe']
        topk_coords_det = ctx['topk_coords_det']
        memory = ctx['memory']
        dec_in = ctx['decoder_inputs']

        # Detached pseudo-label generation using the SHARED decoder as Refiner.
        empty_pseudo = [
            dict(
                boxes=batch_inputs.new_empty((0, 4)),
                labels=batch_inputs.new_empty((0,), dtype=torch.long),
                scores=batch_inputs.new_empty((0,)))
            for _ in batch_data_samples
        ]
        run_online_refiner = (
            (not self.use_precomputed_pseudo) or self.merge_online_refiner_pseudo)
        with torch.no_grad():
            if (not run_online_refiner) or ctx['fused_prior'] is None:
                q_content_rf = q_pos_rf = rf_valid = None
            else:
                q_content_rf, q_pos_rf, rf_valid = self._build_refiner_queries(
                    ctx['fused_prior'].detach(),
                    self.mgl_embeddings.detach(),
                    fallback='empty')
            if q_content_rf is None:
                pseudo = empty_pseudo
            else:
                num_rf = q_content_rf.shape[1]
                joint_query_det = torch.cat(
                    [q_content_rf, q_daqe.detach()], dim=1)
                joint_refs_det = torch.cat(
                    [q_pos_rf, topk_coords_det.detach()], dim=1)
                rf_mask = self._build_refiner_attn_mask(
                    num_rf, self.num_queries, batch_inputs.device)
                dec_in_det = {
                    k: (v.detach() if isinstance(v, Tensor) else v)
                    for k, v in dec_in.items()
                }
                rf_dec_out = self._run_shared_decoder(
                    joint_query_det, joint_refs_det, memory.detach(),
                    dec_in_det, dn_mask=rf_mask)
                rf_hidden = rf_dec_out['hidden_states'][:, :, :num_rf, :]
                rf_refs = [r[:, :num_rf, :] for r in rf_dec_out['references']]
                rf_cls_all, rf_box_all = self.bbox_head(rf_hidden, rf_refs)
                rf_cls_last = rf_cls_all[-1]
                rf_box_last = rf_box_all[-1]

                pseudo = []
                for idx in range(len(batch_data_samples)):
                    keep = rf_valid[idx]
                    if keep.any():
                        pseudo.extend(filter_pseudo_instances(
                            rf_cls_last[idx:idx + 1, keep],
                            rf_box_last[idx:idx + 1, keep],
                            score_threshold=self.pseudo_score_threshold,
                            min_size=self.pseudo_min_size,
                            topk=self.pseudo_topk,
                            nms_threshold=self.pseudo_nms_threshold))
                    else:
                        pseudo.append(dict(
                            boxes=batch_inputs.new_empty((0, 4)),
                            labels=batch_inputs.new_empty((0,), dtype=torch.long),
                            scores=batch_inputs.new_empty((0,))))

        pseudo_samples = self._samples_with_pseudo(
            batch_data_samples, pseudo,
            merge_existing=self.use_precomputed_pseudo,
            iou_thr=self.pseudo_nms_threshold)

        # DDP fix: self.bbox_head.loss calls reduce_mean for
        # sync_cls_avg_factor=True, so it must run on ALL ranks or NCCL
        # deadlocks when one rank has 0 pseudo boxes and another has >0.
        local_has_pseudo = any(len(s.gt_instances) > 0 for s in pseudo_samples)
        global_has_pseudo = local_has_pseudo
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            has_flag = torch.tensor(
                [1 if local_has_pseudo else 0],
                device=batch_inputs.device, dtype=torch.int64)
            torch.distributed.all_reduce(
                has_flag, op=torch.distributed.ReduceOp.MAX)
            global_has_pseudo = bool(has_flag.item())

        if not global_has_pseudo:
            zero = next(self.parameters()).sum() * 0.0
            return {'unsup.loss_empty': zero}

        # Student main decoder pass on Q_DAQE (NO CDN on unlabeled data, Eq. 12).
        dec_out = self._run_shared_decoder(
            q_daqe, topk_coords_det, memory, dec_in, dn_mask=None)
        raw_losses = self.bbox_head.loss(
            hidden_states=dec_out['hidden_states'],
            references=dec_out['references'],
            enc_outputs_class=None,
            enc_outputs_coord=None,
            dn_meta=None,
            batch_data_samples=pseudo_samples)
        # Ranks with 0 pseudo boxes still join the collectives but contribute
        # no gradient (avoiding a false pure-background penalty).
        rank_scale = self.unsup_weight if local_has_pseudo else 0.0
        return {f'unsup.{name}': rank_scale * value
                for name, value in raw_losses.items()}

    def loss(self, batch_inputs: Tensor, batch_data_samples) -> dict:
        labeled = [i for i, sample in enumerate(batch_data_samples)
                   if not sample.metainfo.get('is_unlabeled', False)]
        unlabeled = [i for i, sample in enumerate(batch_data_samples)
                     if sample.metainfo.get('is_unlabeled', False)]
        losses = {}
        if labeled:
            losses.update(self._loss_labeled(
                batch_inputs[labeled],
                [batch_data_samples[i] for i in labeled]))
        if unlabeled:
            losses.update(self._loss_unlabeled(
                batch_inputs[unlabeled],
                [batch_data_samples[i] for i in unlabeled]))
        return losses
