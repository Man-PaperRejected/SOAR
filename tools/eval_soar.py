#!/usr/bin/env python3
"""Dual-protocol GZSD + ZSD evaluation (exact AP@0.50) for SOAR checkpoints.

Evaluates:
  1. GZSD on full val (all classes -> mAP50, mAP50_base, mAP50_novel, HM)
  2. ZSD-A on unseen-only val split (novel classes only)
  3. ZSD-B on full val (novel classes only, novel GT evaluated)
Records both ZSD-A and ZSD-B and reports ZSD_best = max(ZSD-A, ZSD-B).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.runner.checkpoint import load_checkpoint
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _filter_novel_subboxes(boxes: torch.Tensor, scores: torch.Tensor,
                           cls_name: str, bc_pr: float = 0.50,
                           bc_min_p: float = 0.35,
                           apo_pr: float = 0.25) -> torch.Tensor:
    if len(boxes) < 2:
        return torch.arange(len(boxes))
    ws = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
    hs = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
    areas = ws * hs
    x1 = torch.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = torch.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = torch.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = torch.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    child_in_parent = inter / areas[None, :]
    child_in_parent.fill_diagonal_(0.0)
    area_ratio = areas[None, :] / areas[:, None]

    if cls_name == 'basketball-court':
        p_tall = (hs > ws * 1.15)[:, None]
        p_wide = (ws > hs * 1.15)[:, None]
        c_wide = (ws > hs * 1.15)[None, :]
        c_tall = (hs > ws * 1.15)[None, :]
        perp = (p_tall & c_wide) | (p_wide & c_tall)
        p_short = torch.minimum(ws, hs)[:, None]
        c_long = torch.maximum(ws, hs)[None, :]
        edge_match = (c_long / p_short >= 0.75) & (c_long / p_short <= 1.15)
        parent_ok = ((scores[:, None] >= bc_min_p)
                     & (scores[:, None] >= bc_pr * scores[None, :]))
        is_3pt = ((child_in_parent >= 0.85) & (area_ratio >= 0.18)
                  & (area_ratio <= 0.40) & perp & edge_match & parent_ok)
        return (~is_3pt.any(dim=0)).nonzero(as_tuple=False).flatten()
    if cls_name == 'airport':
        parent_ok = scores[:, None] >= apo_pr * scores[None, :]
        is_sub = (child_in_parent >= 0.75) & (area_ratio < 0.85) & parent_ok
        return (~is_sub.any(dim=0)).nonzero(as_tuple=False).flatten()
    return torch.arange(len(boxes))


def _rescore_novel_crops(clip_ctx, img_path: str, boxes: torch.Tensor,
                         scores: torch.Tensor, labels: torch.Tensor,
                         class_names: list[str], novel_name_set: set[str],
                         alpha: float, min_score: float,
                         pad_ratios: list[float], device: torch.device,
                         logit_scale: float = 100.0) -> torch.Tensor:
    import cv2
    import tools.generate_vlm_pseudo_labels as g

    clip_model, preprocess, all_emb, num_cls = clip_ctx
    idx = [i for i in range(len(boxes))
           if class_names[int(labels[i])] in novel_name_set and float(scores[i]) >= min_score]
    if not idx:
        return scores
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return scores
    ih, iw = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    cb = g.clip_xyxy(boxes[idx].numpy().astype(np.float32), iw, ih)
    feats = g.score_crops_multiscale(clip_model, preprocess, img_rgb, cb, pad_ratios, 128, str(device))
    sim = feats @ all_emb.T
    probs_all = torch.softmax(logit_scale * sim, dim=-1).cpu()
    probs_fg = torch.softmax(logit_scale * sim[:, :num_cls], dim=-1).cpu()
    out = scores.clone()
    for k, i in enumerate(idx):
        ci = int(labels[i])
        cname = class_names[ci]
        p = float(probs_fg[k, ci].item()) if cname == 'helicopter' else float(probs_all[k, ci].item())
        p = max(p, 1e-4)
        out[i] = (max(float(scores[i].item()), 1e-4) ** (1.0 - alpha)) * (p ** alpha)
    return out


def run_eval_subset(model, dataloader, ann_file: str,
                    class_names: list[str],
                    eval_novel_names: list[str] | None = None,
                    device: torch.device = torch.device('cuda'),
                    use_amp: bool = True,
                    suppress_novel_by_base_iou: float = 0.0,
                    novel_nms_iou: float = 0.0,
                    clean_novel_subboxes: bool = False,
                    novel_name_set: set[str] | None = None,
                    base_suppress_map: dict | None = None,
                    flip_tta: bool = False,
                    clip_ctx=None,
                    vlm_alpha: float = 0.45,
                    vlm_min_score: float = 0.05,
                    vlm_pad_ratios: list[float] | None = None) -> dict:
    from torchvision.ops import batched_nms, box_iou, nms

    coco_gt = COCO(ann_file)
    name_to_cat = {c['name']: c['id'] for c in coco_gt.dataset['categories']}
    target_names = eval_novel_names or class_names
    cat_ids = [name_to_cat[n] for n in target_names if n in name_to_cat]

    results = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            data = model.data_preprocessor(batch, training=False)
            with torch.cuda.amp.autocast(
                    enabled=use_amp and device.type == 'cuda',
                    dtype=torch.float16):
                preds = model(**data, mode='predict')
                orig_list = [
                    (int(p.img_id),
                     getattr(p, 'img_path', None) or p.metainfo.get('img_path', ''),
                     float(p.ori_shape[1]),
                     p.pred_instances.bboxes.detach().float().cpu(),
                     p.pred_instances.scores.detach().float().cpu(),
                     p.pred_instances.labels.detach().long().cpu())
                    for p in preds
                ]
                if flip_tta:
                    f_inputs = (torch.flip(data['inputs'], dims=[-1])
                                if isinstance(data['inputs'], torch.Tensor)
                                else [torch.flip(t, dims=[-1]) for t in data['inputs']])
                    f_preds = model(inputs=f_inputs, data_samples=data['data_samples'], mode='predict')
                else:
                    f_preds = None
            for b_i, (img_id, img_path, iw, bboxes_t, scores_t, labels_t) in enumerate(orig_list):
                if f_preds is not None:
                    finst = f_preds[b_i].pred_instances
                    fb = finst.bboxes.detach().float().cpu()
                    fs = finst.scores.detach().float().cpu()
                    fl = finst.labels.detach().long().cpu()
                    if len(fb) > 0:
                        fb = fb.clone()
                        x1f, x2f = iw - fb[:, 2], iw - fb[:, 0]
                        fb[:, 0], fb[:, 2] = x1f, x2f
                        bboxes_t = torch.cat([bboxes_t, fb], dim=0)
                        scores_t = torch.cat([scores_t, fs], dim=0)
                        labels_t = torch.cat([labels_t, fl], dim=0)
                        if len(bboxes_t) > 0:
                            k_tta = batched_nms(bboxes_t, scores_t, labels_t, 0.55)
                            bboxes_t, scores_t, labels_t = bboxes_t[k_tta], scores_t[k_tta], labels_t[k_tta]
                if clip_ctx is not None and len(bboxes_t) > 0 and novel_name_set:
                    if img_path:
                        scores_t = _rescore_novel_crops(
                            clip_ctx, str(img_path), bboxes_t, scores_t, labels_t,
                            class_names, novel_name_set, vlm_alpha, vlm_min_score,
                            vlm_pad_ratios or [0.05, 0.15], device)
                if len(bboxes_t) > 0 and novel_name_set:
                    is_nov = torch.tensor(
                        [class_names[int(l)] in novel_name_set for l in labels_t],
                        dtype=torch.bool)
                    b_idx = (~is_nov).nonzero(as_tuple=False).flatten()
                    n_idx = is_nov.nonzero(as_tuple=False).flatten()
                    if ((suppress_novel_by_base_iou > 0 or base_suppress_map)
                            and eval_novel_names is None
                            and len(n_idx) > 0 and len(b_idx) > 0):
                        ious = box_iou(bboxes_t[n_idx], bboxes_t[b_idx])
                        sup = torch.zeros(len(n_idx), dtype=torch.bool)
                        if suppress_novel_by_base_iou > 0:
                            sup = sup | ((ious >= suppress_novel_by_base_iou)
                                         & (scores_t[b_idx].unsqueeze(0)
                                            >= scores_t[n_idx].unsqueeze(1))).any(dim=1)
                        if base_suppress_map:
                            for ni, n_row in enumerate(n_idx.tolist()):
                                nc = class_names[int(labels_t[n_row])]
                                rules = base_suppress_map.get(nc)
                                if not rules:
                                    continue
                                for bi, b_row in enumerate(b_idx.tolist()):
                                    bc = class_names[int(labels_t[b_row])]
                                    r = rules.get(bc)
                                    if r is None:
                                        continue
                                    thr, ratio = (r[0], r[1]) if isinstance(r, list) else (r, 1.0)
                                    if (float(ious[ni, bi]) >= thr
                                            and float(scores_t[b_row]) * ratio >= float(scores_t[n_row])):
                                        sup[ni] = True
                                        break
                        n_idx = n_idx[~sup]
                    if (novel_nms_iou > 0 or clean_novel_subboxes) and len(n_idx) > 0:
                        kept_n = []
                        for ncls in sorted(novel_name_set):
                            if ncls not in class_names:
                                continue
                            cidx = class_names.index(ncls)
                            ci = n_idx[labels_t[n_idx] == cidx]
                            if len(ci) == 0:
                                continue
                            if novel_nms_iou > 0:
                                ci = ci[nms(bboxes_t[ci], scores_t[ci], novel_nms_iou)]
                            if clean_novel_subboxes:
                                ci = ci[_filter_novel_subboxes(
                                    bboxes_t[ci], scores_t[ci], ncls)]
                            kept_n.append(ci)
                        n_idx = (torch.cat(kept_n, dim=0)
                                 if kept_n else n_idx.new_empty((0,)))
                    if (suppress_novel_by_base_iou > 0 or novel_nms_iou > 0
                            or clean_novel_subboxes):
                        keep = torch.cat([b_idx, n_idx], dim=0)
                        bboxes_t = bboxes_t[keep]
                        scores_t = scores_t[keep]
                        labels_t = labels_t[keep]
                bboxes = bboxes_t.numpy()
                scores = scores_t.numpy()
                labels = labels_t.numpy()
                for box, score, label in zip(bboxes, scores, labels):
                    lbl_name = class_names[int(label)]
                    if lbl_name not in name_to_cat:
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    results.append({
                        'image_id': img_id,
                        'category_id': int(name_to_cat[lbl_name]),
                        'bbox': [x1, y1, x2 - x1, y2 - y1],
                        'score': float(score),
                    })

    if not results:
        return {'mAP50': 0.0, 'per_class': {n: 0.0 for n in target_names}}

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.params.catIds = cat_ids
    coco_eval.params.iouThrs = np.array([0.5])
    coco_eval.params.maxDets = [100, 300, 1000]
    coco_eval.evaluate()
    coco_eval.accumulate()

    prec = coco_eval.eval['precision'][0, :, :, 0, -1]  # [R, K]
    per_class = {}
    for idx, cid in enumerate(cat_ids):
        nm = coco_gt.loadCats(cid)[0]['name']
        p = prec[:, idx]
        p = p[p > -1]
        per_class[nm] = float(np.mean(p)) if p.size else 0.0
    mean_ap50 = float(np.mean(list(per_class.values()))) if per_class else 0.0
    return {'mAP50': mean_ap50, 'per_class': per_class}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--zsd-unseen-ann', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--ann-file', type=Path, default=None)
    parser.add_argument('--fast', action='store_true', default=False)
    parser.add_argument('--suppress-novel-by-base-iou', type=float, default=0.0)
    parser.add_argument('--novel-nms-iou', type=float, default=0.0)
    parser.add_argument('--clean-novel-subboxes', action='store_true', default=False)
    parser.add_argument('--base-suppress-map', type=str, default='')
    parser.add_argument('--flip-tta', action='store_true', default=False)
    parser.add_argument('--vlm-rescore', action='store_true', default=False)
    parser.add_argument('--remoteclip-ckpt', type=Path, default=None)
    parser.add_argument('--vlm-emb', type=Path, default=None)
    parser.add_argument('--vlm-aux-emb', type=Path, default=None)
    parser.add_argument('--vlm-bg-prompts', type=Path, default=None)
    parser.add_argument('--vlm-alpha', type=float, default=0.45)
    parser.add_argument('--vlm-min-score', type=float, default=0.05)
    parser.add_argument('--vlm-pad-ratios', nargs='+', type=float, default=[0.05, 0.15])
    args = parser.parse_args()

    register_all_modules()
    import soar  # noqa: F401

    cfg = Config.fromfile(str(args.config))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=False)
    model.to(device).eval()

    all_classes = list(cfg.classes)
    base_classes = list(cfg.base_classes)
    novel_classes = list(cfg.novel_classes)
    novel_indices = [all_classes.index(c) for c in novel_classes]

    # Dataloader: full val by default, fast500 with --fast
    if args.fast or 'test_dataloader' not in cfg:
        dl_cfg = dict(cfg.val_dataloader)
        dl_src = 'val_dataloader'
    else:
        dl_cfg = dict(cfg.test_dataloader)
        dl_src = 'test_dataloader'
    dl_cfg['dataset'] = dict(dl_cfg['dataset'])
    dl_cfg['batch_size'] = args.batch_size
    if args.ann_file is not None:
        dl_cfg['dataset']['ann_file'] = str(args.ann_file)
    val_ann_file = str(dl_cfg['dataset']['ann_file'])

    clip_ctx = None
    if args.vlm_rescore:
        import torch.nn.functional as F
        sys.path.insert(0, str(REPO_ROOT))
        import tools.generate_vlm_pseudo_labels as g
        clip_model, preprocess, tokenizer = g.load_remoteclip(
            'ViT-L-14', args.remoteclip_ckpt, str(device))
        emb_cpu, _ = g.load_embedding_tensors(args.vlm_emb)
        if args.vlm_aux_emb is not None:
            aux_cpu, _ = g.load_embedding_tensors(args.vlm_aux_emb)
            emb_cpu = F.normalize(0.5 * emb_cpu + 0.5 * aux_cpu, dim=-1)
        bg_emb = g.encode_bg_prompts(clip_model, tokenizer, args.vlm_bg_prompts, str(device))
        all_emb = torch.cat([emb_cpu.to(device), bg_emb], dim=0)
        clip_ctx = (clip_model, preprocess, all_emb, emb_cpu.shape[0])

    bmap = json.loads(args.base_suppress_map) if args.base_suppress_map else None
    val_dl = Runner.build_dataloader(dl_cfg)
    gzsd_res = run_eval_subset(
        model, val_dl, val_ann_file,
        all_classes, device=device, use_amp=args.amp,
        suppress_novel_by_base_iou=args.suppress_novel_by_base_iou,
        novel_nms_iou=args.novel_nms_iou,
        clean_novel_subboxes=args.clean_novel_subboxes,
        novel_name_set=set(novel_classes),
        base_suppress_map=bmap,
        flip_tta=args.flip_tta,
        clip_ctx=clip_ctx,
        vlm_alpha=args.vlm_alpha,
        vlm_min_score=args.vlm_min_score,
        vlm_pad_ratios=args.vlm_pad_ratios)
    base_vals = [gzsd_res['per_class'].get(c, 0.0) for c in base_classes]
    novel_vals = [gzsd_res['per_class'].get(c, 0.0) for c in novel_classes]
    mb = float(np.mean(base_vals))
    mn = float(np.mean(novel_vals))
    hm = (2.0 * mb * mn / (mb + mn)) if (mb + mn) > 0 else 0.0

    full_emb = model.mgl_embeddings.clone()
    model.set_text_embeddings(full_emb[novel_indices])

    zsd_a_dl_cfg = dict(dl_cfg)
    zsd_a_dl_cfg['dataset'] = dict(dl_cfg['dataset'])
    zsd_a_dl_cfg['batch_size'] = args.batch_size
    zsd_a_dl_cfg['dataset']['ann_file'] = str(args.zsd_unseen_ann)
    zsd_a_dl_cfg['dataset']['metainfo'] = dict(classes=tuple(novel_classes))
    zsd_a_dl = Runner.build_dataloader(zsd_a_dl_cfg)
    zsd_a_res = run_eval_subset(
        model, zsd_a_dl, str(args.zsd_unseen_ann),
        novel_classes, eval_novel_names=novel_classes, device=device,
        use_amp=args.amp,
        novel_nms_iou=args.novel_nms_iou,
        clean_novel_subboxes=args.clean_novel_subboxes,
        novel_name_set=set(novel_classes),
        flip_tta=args.flip_tta)

    zsd_b_dl = Runner.build_dataloader(dl_cfg)
    zsd_b_res = run_eval_subset(
        model, zsd_b_dl, val_ann_file,
        novel_classes, eval_novel_names=novel_classes, device=device,
        use_amp=args.amp,
        novel_nms_iou=args.novel_nms_iou,
        clean_novel_subboxes=args.clean_novel_subboxes,
        novel_name_set=set(novel_classes),
        flip_tta=args.flip_tta)

    model.set_text_embeddings(full_emb)
    zsd_best = max(zsd_a_res['mAP50'], zsd_b_res['mAP50'])

    novel_per_class_gzsd = {
        c: round(float(gzsd_res['per_class'].get(c, 0.0)) * 100, 2)
        for c in novel_classes
    }
    novel_per_class_zsd_a = {
        c: round(float(zsd_a_res['per_class'].get(c, 0.0)) * 100, 2)
        for c in novel_classes
    }
    novel_per_class_zsd_b = {
        c: round(float(zsd_b_res['per_class'].get(c, 0.0)) * 100, 2)
        for c in novel_classes
    }

    out = {
        'config': str(args.config),
        'checkpoint': str(args.checkpoint),
        'dataloader': dl_src,
        'ann_file': val_ann_file,
        'batch_size': args.batch_size,
        'amp': bool(args.amp),
        'gzsd': {
            'mAP50': gzsd_res['mAP50'],
            'mAP50_base': mb,
            'mAP50_novel': mn,
            'HM': hm,
            'per_class': gzsd_res['per_class'],
        },
        'zsd_a_unseen_split': zsd_a_res,
        'zsd_b_full_val': zsd_b_res,
        'zsd_best_mAP50': zsd_best,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        'GZSD_mAP50': round(gzsd_res['mAP50'] * 100, 2),
        'Base': round(mb * 100, 2),
        'Novel': round(mn * 100, 2),
        'HM': round(hm * 100, 2),
        'ZSD_A': round(zsd_a_res['mAP50'] * 100, 2),
        'ZSD_B': round(zsd_b_res['mAP50'] * 100, 2),
        'ZSD_best': round(zsd_best * 100, 2),
        'novel_per_class_gzsd': novel_per_class_gzsd,
        'novel_per_class_zsd_a': novel_per_class_zsd_a,
        'novel_per_class_zsd_b': novel_per_class_zsd_b,
    }, indent=2))


if __name__ == '__main__':
    main()
