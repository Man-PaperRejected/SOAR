#!/usr/bin/env python3
"""End-to-end synthetic smoke test for the paper-faithful SOAR implementation.

Tests every SOAR code path using randomly generated noise images and synthetic
GT annotations (no dataset I/O required):
1. Loads real RemoteCLIP-RN50 MGL embeddings (if present; else deterministic).
2. Stage-1 CDN path (refiner_replace_prob=0.0): forward/backward/step + grad check.
3. Stage-1 Refiner replacement path (refiner_replace_prob=1.0): shared decoder
   forward/backward/step + grad flow through refiner_text_proj, LAQE, decoder.
4. Stage-2 mixed labeled + unlabeled batch: single backbone pass on unlabeled,
   detached Refiner pseudo-labels, unsup.* loss (NO unsup.dn_*), backward/step.
5. Open-vocabulary / zero-shot inference: 20 classes -> dynamic swap to 4 novel.
6. Checkpoint save & reload verification + full paper Swin-T config build check.
7. Optional tiny CUDA pass (gracefully skips on shared-GPU OOM).
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.structures import InstanceData
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.utils import register_all_modules

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

register_all_modules()
import soar  # noqa: E402, F401
from soar.head import SOARDINOHead  # noqa: E402
from soar.text_embeddings import load_embedding_bundle  # noqa: E402


DIOR_CLASSES = (
    'ground-track-field', 'stadium', 'dam', 'chimney', 'storage-tank',
    'bridge', 'baseball-field', 'small-vehicle', 'trainstation',
    'tennis-court', 'windmill', 'harbor', 'ship', 'basketball-court',
    'Expressway-Service-area', 'airport', 'overpass', 'airplane',
    'Expressway-toll-station', 'golf-field')


def make_synthetic_sample(img_h: int, img_w: int, device: torch.device,
                          is_unlabeled: bool = False,
                          num_boxes: int = 3,
                          num_classes: int = 20,
                          img_id: int = 0) -> DetDataSample:
    sample = DetDataSample()
    sample.set_metainfo(dict(
        img_id=img_id,
        img_path=f'synthetic_{img_id}.png',
        ori_shape=(img_h, img_w),
        img_shape=(img_h, img_w),
        batch_input_shape=(img_h, img_w),
        pad_shape=(img_h, img_w),
        scale_factor=(1.0, 1.0),
        is_unlabeled=is_unlabeled,
    ))
    gt = InstanceData()
    if is_unlabeled or num_boxes == 0:
        gt.bboxes = torch.empty((0, 4), dtype=torch.float32, device=device)
        gt.labels = torch.empty((0,), dtype=torch.long, device=device)
    else:
        boxes = []
        for i in range(num_boxes):
            x1 = float(10 + (i * 23) % max(1, img_w - 50))
            y1 = float(10 + (i * 19) % max(1, img_h - 50))
            x2 = min(float(img_w - 2), x1 + 28.0)
            y2 = min(float(img_h - 2), y1 + 24.0)
            boxes.append([x1, y1, x2, y2])
        gt.bboxes = torch.tensor(boxes, dtype=torch.float32, device=device)
        gt.labels = torch.tensor(
            [(i * 3) % num_classes for i in range(num_boxes)],
            dtype=torch.long, device=device)
    sample.gt_instances = gt
    return sample


def build_compact_swin_soar(embedding_path: str | None,
                            device: torch.device,
                            text_dims: int = 1024):
    cfg = dict(
        type='SOARDINO',
        num_queries=20,
        num_feature_levels=4,
        with_box_refine=True,
        as_two_stage=True,
        data_preprocessor=dict(
            type='DetDataPreprocessor',
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            bgr_to_rgb=True,
            pad_size_divisor=1),
        backbone=dict(
            type='SwinTransformer',
            embed_dims=48,
            depths=[1, 1, 1, 1],
            num_heads=[3, 3, 6, 6],
            window_size=4,
            mlp_ratio=2,
            qkv_bias=True,
            patch_norm=True,
            out_indices=(1, 2, 3),
            init_cfg=None),
        neck=dict(
            type='ChannelMapper',
            in_channels=[96, 192, 384],
            kernel_size=1,
            out_channels=256,
            act_cfg=None,
            norm_cfg=dict(type='GN', num_groups=8),
            num_outs=4),
        encoder=dict(
            num_layers=1,
            layer_cfg=dict(
                self_attn_cfg=dict(embed_dims=256, num_levels=4, dropout=0.0),
                ffn_cfg=dict(embed_dims=256, feedforward_channels=512, ffn_drop=0.0))),
        decoder=dict(
            num_layers=1,
            return_intermediate=True,
            layer_cfg=dict(
                self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
                cross_attn_cfg=dict(embed_dims=256, num_levels=4, dropout=0.0),
                ffn_cfg=dict(embed_dims=256, feedforward_channels=512, ffn_drop=0.0)),
            post_norm_cfg=None),
        positional_encoding=dict(num_feats=128, normalize=True, offset=0.0, temperature=20),
        bbox_head=dict(
            type='SOARDINOHead',
            num_classes=20,
            embed_dims=256,
            text_dims=text_dims,
            use_open_vocab_cls=True,
            sync_cls_avg_factor=False,
            loss_cls=dict(
                type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=1.0),
            loss_bbox=dict(type='L1Loss', loss_weight=5.0),
            loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
        dn_cfg=dict(
            label_noise_scale=0.5,
            box_noise_scale=1.0,
            group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=10)),
        train_cfg=dict(
            assigner=dict(
                type='HungarianAssigner',
                match_costs=[
                    dict(type='FocalLossCost', weight=2.0),
                    dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                    dict(type='IoUCost', iou_mode='giou', weight=2.0)])),
        test_cfg=dict(max_per_img=15),
        soar_cfg=dict(
            embedding_path=embedding_path,
            class_names=DIOR_CLASSES,
            text_dims=text_dims,
            prior_weight=1.0,
            prior_grid_size=3,
            prior_num_heads=8,
            sigma_divisor=6.0,
            gaussian_compose='sum_clamp',
            use_paqs=True,
            paqs_mode='distance',
            peak_threshold=0.05,
            peak_kernel=3,
            max_peaks=20,
            use_laqe=True,
            laqe_num_heads=8,
            laqe_ffn_dims=512,
            refiner_weight=1.0,
            refiner_replace_prob=0.0,
            extractor_min_area=1,
            extractor_max_boxes=8,
            extractor_num_noise_groups=2,
            extractor_seed=42,
            extractor_deterministic=False,
            unsup_weight=0.5,
            pseudo_score_threshold=0.0,
            pseudo_nms_threshold=0.5,
            pseudo_min_size=0.001,
            pseudo_topk=8),
    )
    model = MODELS.build(cfg).to(device)
    model.init_weights()
    return model, cfg


def assert_all_finite_losses(losses: dict, label: str) -> torch.Tensor:
    assert losses, f'{label}: empty loss dict'
    total = None
    for name, val in losses.items():
        if isinstance(val, (list, tuple)):
            part = sum(val)
        else:
            part = val
        assert torch.isfinite(part).all(), f'{label}: non-finite loss {name}={part}'
        total = part if total is None else total + part
    assert torch.isfinite(total).all(), f'{label}: non-finite total loss'
    return total


def run_suite_on_device(device: torch.device, emb_path: str | None) -> None:
    print(f'\n=== Running Synthetic SOAR Smoke Suite on {device} ===')
    torch.manual_seed(3407)
    model, _ = build_compact_swin_soar(emb_path, device)
    assert isinstance(model.bbox_head, SOARDINOHead)
    print(f'[1] Built compact Swin-T SOARDINO | embedding_meta={model.embedding_metadata}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    img_h, img_w = 128, 128
    noise_labeled = torch.randn(2, 3, img_h, img_w, device=device)
    gt_labeled = [
        make_synthetic_sample(img_h, img_w, device, is_unlabeled=False, num_boxes=3, img_id=0),
        make_synthetic_sample(img_h, img_w, device, is_unlabeled=False, num_boxes=2, img_id=1),
    ]

    # Check 2: Stage-1 CDN path
    model.train()
    model.refiner_replace_prob = 0.0
    optimizer.zero_grad()
    losses_cdn = model.loss(noise_labeled, gt_labeled)
    assert any(k.startswith('sup.dn_') for k in losses_cdn), 'expected sup.dn_* in CDN mode'
    assert 'prior.loss_prior' in losses_cdn
    total_cdn = assert_all_finite_losses(losses_cdn, 'Stage1-CDN')
    total_cdn.backward()
    for mod_name in ('backbone', 'background_prior', 'encoder', 'laqe', 'decoder'):
        grads = [p.grad.abs().sum().item() for p in getattr(model, mod_name).parameters()
                 if p.grad is not None]
        assert grads and sum(grads) > 0, f'Stage1-CDN: zero grad in {mod_name}'
    cls_grads = [p.grad.abs().sum().item() for p in model.bbox_head.cls_branches.parameters()
                 if p.grad is not None]
    assert cls_grads and sum(cls_grads) > 0, 'Stage1-CDN: zero grad in MGLProjection cls_branches'
    optimizer.step()
    print(f'[2] Stage-1 CDN path OK | total_loss={total_cdn.item():.4f} | keys={len(losses_cdn)}')

    # Check 3: Stage-1 Refiner replacement path (shared decoder!)
    model.refiner_replace_prob = 1.0
    optimizer.zero_grad()
    losses_rf = model.loss(noise_labeled, gt_labeled)
    assert not any(k.startswith('sup.dn_') for k in losses_rf), 'unexpected sup.dn_* in Refiner mode'
    assert 'refiner.loss_cls' in losses_rf and 'refiner.loss_bbox' in losses_rf
    total_rf = assert_all_finite_losses(losses_rf, 'Stage1-Refiner')
    total_rf.backward()
    assert model.refiner_text_proj.weight.grad is not None
    assert model.refiner_text_proj.weight.grad.abs().sum().item() > 0
    laqe_grad = sum(p.grad.abs().sum().item() for p in model.laqe.parameters() if p.grad is not None)
    assert laqe_grad > 0, 'Stage1-Refiner: zero grad in LAQE'
    optimizer.step()
    print(f'[3] Stage-1 Refiner replacement path OK | total_loss={total_rf.item():.4f} | keys={len(losses_rf)}')

    # Check 4: Stage-2 mixed labeled + unlabeled batch
    model.refiner_replace_prob = 0.0
    noise_mixed = torch.randn(2, 3, img_h, img_w, device=device)
    samples_mixed = [
        make_synthetic_sample(img_h, img_w, device, is_unlabeled=False, num_boxes=3, img_id=10),
        make_synthetic_sample(img_h, img_w, device, is_unlabeled=True, num_boxes=0, img_id=11),
    ]
    optimizer.zero_grad()
    losses_s2 = model.loss(noise_mixed, samples_mixed)
    assert 'sup.loss_cls' in losses_s2 and 'prior.loss_prior' in losses_s2
    assert any(k.startswith('unsup.') for k in losses_s2), 'expected unsup.* in Stage2'
    assert not any(k.startswith('unsup.dn_') for k in losses_s2), 'Stage2 must NOT compute CDN on unlabeled!'
    total_s2 = assert_all_finite_losses(losses_s2, 'Stage2-Mixed')
    total_s2.backward()
    optimizer.step()
    unsup_keys = [k for k in losses_s2 if k.startswith('unsup.')]
    print(f'[4] Stage-2 mixed path OK | total_loss={total_s2.item():.4f} | unsup_keys={unsup_keys}')

    # Check 5: Verify LAQE output is genuinely IMAGE-CONDITIONED (fixes P0 bug!)
    model.eval()
    with torch.no_grad():
        img_a = torch.randn(1, 3, img_h, img_w, device=device)
        img_b = img_a + 3.0
        s_a = [make_synthetic_sample(img_h, img_w, device, is_unlabeled=True, img_id=20)]
        s_b = [make_synthetic_sample(img_h, img_w, device, is_unlabeled=True, img_id=21)]
        q_a = model._encode_and_enhance(model.extract_feat(img_a), s_a)['q_daqe']
        q_b = model._encode_and_enhance(model.extract_feat(img_b), s_b)['q_daqe']
        diff = (q_a - q_b).abs().max().item()
        assert diff > 1e-4, f'LAQE queries appear image-independent (diff={diff})!'
        print(f'[5] Image-conditioned Q_DAQE verified | max|q_a - q_b|={diff:.4f}')

    # Check 6: Open-vocab inference with 20 classes -> dynamic swap to 4 novel classes
    with torch.no_grad():
        preds_20 = model.predict(img_a, copy.deepcopy(s_a), rescale=False)
        assert len(preds_20) == 1
        assert int(preds_20[0].pred_instances.labels.max().item()) < 20 if len(preds_20[0].pred_instances) else True
        orig_emb = model.mgl_embeddings.clone()
        novel_4_emb = orig_emb[[0, 10, 13, 15]]  # GTF, WM, BC, APO
        model.set_text_embeddings(novel_4_emb)
        assert model.bbox_head.num_classes == 4
        preds_4 = model.predict(img_a, copy.deepcopy(s_a), rescale=False)
        assert len(preds_4) == 1
        if len(preds_4[0].pred_instances):
            assert int(preds_4[0].pred_instances.labels.max().item()) < 4
        model.set_text_embeddings(orig_emb)
        print('[6] Open-vocabulary 20 -> 4 novel dynamic swap inference OK')

    # Check 7: Checkpoint save & reload
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / 'soar_smoke.pth'
        torch.save(model.state_dict(), ckpt_path)
        reloaded, _ = build_compact_swin_soar(emb_path, device)
        reloaded.load_state_dict(torch.load(ckpt_path, map_location=device), strict=True)
        for k, v in model.state_dict().items():
            assert torch.allclose(v, reloaded.state_dict()[k]), f'mismatch on {k}'
        print('[7] Checkpoint save & strict reload OK')


def check_full_paper_configs(emb_path: str | None) -> None:
    print('\n=== Checking Full Paper Swin-T Config Build ===')
    for rel_cfg in (
        'configs/soar_swint_dior_stage1.py',
        'configs/soar_swint_dior_stage2.py',
        'configs/soar_swint_dota_stage1.py',
        'configs/soar_swint_dota_stage2.py',
    ):
        cfg = Config.fromfile(str(REPO_ROOT / rel_cfg))
        cfg.model.backbone.init_cfg = None
        if emb_path is None:
            cfg.model.soar_cfg.embedding_path = None
        model = MODELS.build(cfg.model)
        assert isinstance(model.bbox_head, SOARDINOHead)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f'[CFG OK] {rel_cfg} | params={n_params:.1f}M | queries={model.num_queries}')


def main() -> None:
    emb_candidate = REPO_ROOT / 'work_dirs/soar/data/embeddings/mgl_remoteclip_rn50.pth'
    emb_path = str(emb_candidate) if emb_candidate.is_file() else None
    if emb_path is not None:
        emb, meta = load_embedding_bundle(emb_path, expected_names=DIOR_CLASSES)
        print(f'Loaded real MGL bundle: shape={tuple(emb.shape)}, meta={meta}')
    else:
        print('RemoteCLIP bundle not found; using deterministic debug embeddings')

    run_suite_on_device(torch.device('cpu'), emb_path)
    check_full_paper_configs(emb_path)

    if torch.cuda.is_available():
        try:
            run_suite_on_device(torch.device('cuda'), emb_path)
        except torch.cuda.OutOfMemoryError:
            print('[CUDA SKIP] Shared GPU raised OutOfMemoryError; CPU suite PASSED.')
    else:
        print('[CUDA SKIP] CUDA unavailable; CPU suite PASSED.')

    print('\nALL SYNTHETIC SMOKE CHECKS PASSED.')


if __name__ == '__main__':
    main()
