#!/usr/bin/env python3
"""Round-2 pseudo-label generator using detector outputs and RemoteCLIP."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou, nms

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import tools.generate_vlm_pseudo_labels as g  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--unlabeled-ann', type=Path, required=True)
    p.add_argument('--img-prefix', type=Path,
                   default=Path('/data/Dataset/DOTA_DIOR/DD/train2017/'))
    p.add_argument('--embedding-path', type=Path)
    p.add_argument('--aux-embedding-path', type=Path)
    p.add_argument('--aux-weight', type=float, default=0.5)
    p.add_argument('--bg-prompts', type=Path,
                   default=PROJECT / 'resources/aerial_bg_prompts.json')
    p.add_argument('--remoteclip-ckpt', type=Path)
    p.add_argument('--model-name', default='ViT-L-14')
    p.add_argument('--out-json', type=Path, required=True)
    p.add_argument('--raw-cache', type=Path)
    p.add_argument('--replay-raw', type=Path)
    p.add_argument('--merge-raw', nargs='+', type=Path)
    p.add_argument('--base-score-thr', type=float, default=0.35)
    p.add_argument('--novel-det-thr', type=float, default=0.20)
    p.add_argument('--novel-det-vlm-thr', type=float, default=0.20)
    p.add_argument('--rescue-det-thr', type=float, default=0.10)
    p.add_argument('--rescue-vlm-thr', type=float, default=0.50)
    p.add_argument('--override-vlm-thr', type=float, default=0.70)
    p.add_argument('--bg-margin', type=float, default=0.05)
    p.add_argument('--airport-min-max-wh', type=float, default=140.0)
    p.add_argument('--max-proposals-per-img', type=int, default=60)
    p.add_argument('--min-box-px', type=float, default=12.0)
    p.add_argument('--pad-ratios', nargs='+', type=float, default=[0.15, 0.40])
    p.add_argument('--logit-scale', type=float, default=100.0)
    p.add_argument('--score-det-gamma', type=float, default=0.5)
    p.add_argument('--nms-iou', type=float, default=0.5)
    p.add_argument('--suppress-nov-by-base-iou', type=float, default=0.6)
    p.add_argument('--no-rescue', action='store_true', default=False)
    p.add_argument('--clean-subboxes', action='store_true', default=False)
    p.add_argument('--novel-only-pass', action='store_true', default=False)
    p.add_argument('--flip-tta', action='store_true', default=False)
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--max-rounds', type=int, default=3)
    p.add_argument('--per-class-thr', type=str, default='')
    p.add_argument('--clip-batch-size', type=int, default=128)
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--max-images', type=int, default=0)
    p.add_argument('--eval-gt-ann', type=Path)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def _filter_novel_subboxes(boxes: torch.Tensor, scores: torch.Tensor,
                           cls_name: str, bc_pr: float = 0.50,
                           bc_min_p: float = 0.25,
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


def export_r2(
    unlabeled_coco: dict[str, Any],
    cands_by_img: dict[int, list[dict[str, Any]]],
    class_names: list[str],
    novel_indices: set[int],
    cat_name_to_id: dict[str, int],
    args: argparse.Namespace,
    processed_img_ids: set[int] | None = None,
) -> None:
    airport_idx = class_names.index('airport') if 'airport' in class_names else -1
    pc_thr: dict[str, dict[str, Any]] = (
        json.loads(args.per_class_thr) if getattr(args, 'per_class_thr', '') else {})
    round_idx = int(getattr(args, 'round', 0))
    max_rounds = max(int(getattr(args, 'max_rounds', 3)), 1)
    alpha = (min(max((round_idx - 1) / max(max_rounds - 1, 1), 0.0), 1.0)
             if round_idx > 0 else 0.0)
    eff_gamma = (0.35 + 0.30 * alpha) if round_idx > 0 else float(args.score_det_gamma)
    eff_no_rescue = (round_idx >= 2) if round_idx > 0 else bool(getattr(args, 'no_rescue', False))
    eff_clean_sub = (round_idx >= 2) if round_idx > 0 else bool(getattr(args, 'clean_subboxes', False))

    def _p(pc: dict[str, Any], key: str, default: float) -> float:
        if round_idx > 0 and f'{key}_init' in pc and f'{key}_final' in pc:
            v0 = float(pc[f'{key}_init'])
            v1 = float(pc[f'{key}_final'])
            return v0 + (v1 - v0) * alpha
        return float(pc.get(key, default))

    annotations = []
    ann_id = 1
    imgs_with_base = imgs_with_novel = 0
    bg_rejected = overridden = size_rejected = suppressed_nov = subbox_rejected = 0
    cls_counter: Counter[str] = Counter()

    images_out = [
        img for img in unlabeled_coco['images']
        if processed_img_ids is None or int(img['id']) in processed_img_ids
    ]

    for img in images_out:
        iid = int(img['id'])
        cands = cands_by_img.get(iid, [])
        bb, bs, bl, bsrc = [], [], [], []
        nb, ns, nl, nsrc, nfg_ov = [], [], [], [], []

        for c in cands:
            kind = c['kind']
            margin_ok = (c['best_novel_prob'] - c['max_bg_prob']) >= args.bg_margin
            ncls = int(c['best_novel_cls'])
            pc_ov = pc_thr.get(class_names[ncls], {})
            ov_thr = _p(pc_ov, 'override_vlm_thr', args.override_vlm_thr)
            x1, y1, x2, y2 = c['xyxy']
            max_wh = max(x2 - x1, y2 - y1)

            def _size_ok(cls_i: int) -> bool:
                if cls_i == airport_idx and args.airport_min_max_wh > 0:
                    return max_wh >= args.airport_min_max_wh
                return True

            if kind == 'high_base':
                fg_ok = bool(c.get('fg_top_is_novel', c['top_is_novel']))
                fg_p = float(c.get('fg_best_novel_prob', c['best_novel_prob']))
                use_ov_p = fg_p if pc_ov.get('allow_bg_top', False) else float(c['best_novel_prob'])
                use_ov_top = fg_ok if pc_ov.get('allow_bg_top', False) else bool(c['top_is_novel'])
                use_margin = True if pc_ov.get('allow_bg_top', False) else margin_ok
                if use_ov_top and use_ov_p >= ov_thr and use_margin and _size_ok(ncls):
                    det_sc = max(float(c['det_score']), 1e-4)
                    comb = (det_sc ** eff_gamma) * use_ov_p
                    nb.append(c['xyxy']); ns.append(comb); nl.append(ncls)
                    nsrc.append('r2_override'); nfg_ov.append(True)
                    overridden += 1
                else:
                    bb.append(c['xyxy']); bs.append(float(c['det_score']))
                    bl.append(int(c['det_cls'])); bsrc.append('det_base')
            elif kind == 'det_novel':
                pcls = int(c['det_cls'])
                pc = pc_thr.get(class_names[pcls], {})
                dt = _p(pc, 'det_thr', args.novel_det_thr)
                vt = _p(pc, 'vlm_thr', args.novel_det_vlm_thr)
                fg_vt = _p(pc, 'fg_vlm_thr', 0.0)
                allow_bg = bool(pc.get('allow_bg_top', False))
                bm = _p(pc, 'bg_margin', -1.0)
                if float(c['det_score']) < dt:
                    continue
                if not _size_ok(pcls):
                    size_rejected += 1
                    continue
                self_prob = float(c.get('self_cls_prob', c['best_novel_prob']))
                fg_self = float(c.get('fg_self_prob', self_prob))
                if bm >= 0.0 and (self_prob - float(c['max_bg_prob'])) < bm:
                    bg_rejected += 1
                    continue
                vlm_ok = ((self_prob >= vt) and (fg_self >= fg_vt)
                          and (allow_bg or not c['top_is_bg']))
                if vlm_ok:
                    det_sc = max(float(c['det_score']), 1e-4)
                    sc_p = max(fg_self, float(c.get('fg_best_novel_prob', 0.0))) if allow_bg else max(self_prob, float(c['best_novel_prob']))
                    comb = (det_sc ** eff_gamma) * sc_p
                    p_ov = _p(pc, 'override_vlm_thr', args.override_vlm_thr)
                    is_strong_ov = bool(c.get('fg_top_is_novel', False)) and float(c.get('fg_best_novel_prob', 0.0)) >= p_ov
                    nb.append(c['xyxy']); ns.append(comb); nl.append(pcls)
                    nsrc.append('r2_det_novel'); nfg_ov.append(is_strong_ov)
                elif c['top_is_bg']:
                    bg_rejected += 1
            else:
                if eff_no_rescue:
                    continue
                if float(c['det_score']) < args.rescue_det_thr:
                    continue
                if not c['top_is_novel']:
                    if c['top_is_bg']:
                        bg_rejected += 1
                    continue
                if not _size_ok(ncls):
                    size_rejected += 1
                    continue
                if c['best_novel_prob'] >= args.rescue_vlm_thr and margin_ok:
                    det_sc = max(float(c['det_score']), 1e-4)
                    comb = (det_sc ** eff_gamma) * float(c['best_novel_prob'])
                    nb.append(c['xyxy']); ns.append(comb); nl.append(ncls)
                    nsrc.append('r2_rescue'); nfg_ov.append(False)

        if bb and nb and args.suppress_nov_by_base_iou > 0:
            bt = torch.tensor(bb, dtype=torch.float32)
            nt = torch.tensor(nb, dtype=torch.float32)
            bs_t = torch.tensor(bs, dtype=torch.float32)
            ns_t = torch.tensor(ns, dtype=torch.float32)
            ious = box_iou(nt, bt)
            keep_n = []
            for k in range(len(nb)):
                if nfg_ov[k]:
                    keep_n.append(True)
                    continue
                cname_k = class_names[nl[k]]
                s_iou = float(pc_thr.get(cname_k, {}).get('suppress_base_iou', args.suppress_nov_by_base_iou))
                if s_iou <= 0:
                    keep_n.append(True)
                    continue
                drop = bool(((ious[k] >= s_iou) & (bs_t >= ns_t[k])).any().item())
                if drop:
                    suppressed_nov += 1
                keep_n.append(not drop)
            nb = [x for x, k in zip(nb, keep_n) if k]
            ns = [x for x, k in zip(ns, keep_n) if k]
            nl = [x for x, k in zip(nl, keep_n) if k]
            nsrc = [x for x, k in zip(nsrc, keep_n) if k]

        # Also suppress duplicate Base boxes overlapping surviving Novel boxes.
        if bb and nb:
            bt = torch.tensor(bb, dtype=torch.float32)
            nt = torch.tensor(nb, dtype=torch.float32)
            max_iou = box_iou(bt, nt).amax(dim=1).numpy()
            keep_b = max_iou < 0.65
            bb = [x for x, k in zip(bb, keep_b) if k]
            bs = [x for x, k in zip(bs, keep_b) if k]
            bl = [x for x, k in zip(bl, keep_b) if k]
            bsrc = [x for x, k in zip(bsrc, keep_b) if k]

        all_b = bb + nb
        all_s = bs + ns
        all_l = bl + nl
        all_src = bsrc + nsrc
        if not all_b:
            continue

        bt = torch.tensor(all_b, dtype=torch.float32)
        st = torch.tensor(all_s, dtype=torch.float32)
        lt = torch.tensor(all_l, dtype=torch.long)
        keep = batched_nms(bt, st, lt, args.nms_iou)

        if eff_clean_sub and len(keep) > 1:
            kept_list = []
            for cls_i in lt[keep].unique().tolist():
                cm = keep[lt[keep] == cls_i]
                cname = class_names[int(cls_i)]
                if int(cls_i) in novel_indices and len(cm) >= 2:
                    sk = _filter_novel_subboxes(bt[cm], st[cm], cname)
                    subbox_rejected += int(len(cm) - len(sk))
                    cm = cm[sk]
                kept_list.append(cm)
            keep = torch.cat(kept_list, dim=0) if kept_list else keep.new_empty((0,))

        has_b = has_n = False
        for idx in keep.tolist():
            x1, y1, x2, y2 = bt[idx].tolist()
            w, h = x2 - x1, y2 - y1
            if w <= 1.0 or h <= 1.0:
                continue
            ci = int(lt[idx].item())
            cn = class_names[ci]
            if cn not in cat_name_to_id:
                continue
            annotations.append({
                'id': ann_id,
                'image_id': iid,
                'category_id': cat_name_to_id[cn],
                'bbox': [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                'area': round(w * h, 2),
                'iscrowd': 0,
                'score': round(float(st[idx].item()), 4),
                'source': all_src[idx],
            })
            ann_id += 1
            cls_counter[cn] += 1
            if ci in novel_indices:
                has_n = True
            else:
                has_b = True
        imgs_with_base += int(has_b)
        imgs_with_novel += int(has_n)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({
        'info': unlabeled_coco.get('info', {}),
        'licenses': unlabeled_coco.get('licenses', []),
        'images': images_out,
        'categories': unlabeled_coco['categories'],
        'annotations': annotations,
    }), encoding='utf-8')

    print(f'\n=== R2 Pseudo-Label Summary -> {args.out_json} ===')
    print(f'Images: {len(images_out)} | w/Base: {imgs_with_base} | w/Novel: {imgs_with_novel} | '
          f'Boxes: {len(annotations)} | overridden={overridden} | suppressed_nov={suppressed_nov} | '
          f'subbox_rej={subbox_rejected} | size_rej={size_rejected} | bg_rej={bg_rejected}')
    for idx, cn in enumerate(class_names):
        tag = ' [NOVEL]' if idx in novel_indices else ''
        print(f'  {cn:26s}{tag:8s}: {cls_counter.get(cn, 0)}')


def main() -> None:
    args = parse_args()
    unlabeled_coco = json.loads(args.unlabeled_ann.read_text(encoding='utf-8'))
    cat_name_to_id = {c['name']: int(c['id']) for c in unlabeled_coco['categories']}

    if args.merge_raw:
        merged_cands: dict[int, list[dict[str, Any]]] = {}
        merged_ids: set[int] = set()
        class_names = novel_idx_list = None
        for p in args.merge_raw:
            raw = torch.load(p, map_location='cpu')
            class_names = raw['class_names']
            novel_idx_list = raw['novel_indices']
            merged_cands.update(raw['cands_by_img'])
            merged_ids.update(raw['processed_img_ids'])
        if args.raw_cache is not None:
            args.raw_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'class_names': class_names,
                'novel_indices': novel_idx_list,
                'processed_img_ids': sorted(merged_ids),
                'cands_by_img': merged_cands,
            }, args.raw_cache)
        export_r2(unlabeled_coco, merged_cands, class_names, set(novel_idx_list),
                  cat_name_to_id, args, merged_ids)
        if args.eval_gt_ann is not None:
            g.eval_pseudo_vs_gt(args.eval_gt_ann, args.out_json, class_names, set(novel_idx_list))
        return

    if args.replay_raw is not None:
        raw = torch.load(args.replay_raw, map_location='cpu')
        export_r2(unlabeled_coco, raw['cands_by_img'], raw['class_names'],
                  set(raw['novel_indices']), cat_name_to_id, args,
                  set(raw['processed_img_ids']))
        if args.eval_gt_ann is not None:
            g.eval_pseudo_vs_gt(args.eval_gt_ann, args.out_json,
                                raw['class_names'], set(raw['novel_indices']))
        return

    from mmdet.apis import inference_detector, init_detector
    from mmdet.utils import register_all_modules
    from mmengine.config import Config

    register_all_modules()
    cfg = Config.fromfile(str(args.config))
    emb_cpu, emb_names = g.load_embedding_tensors(args.embedding_path)
    if args.aux_embedding_path is not None:
        aux_cpu, _ = g.load_embedding_tensors(args.aux_embedding_path)
        w = float(args.aux_weight)
        emb_cpu = F.normalize((1.0 - w) * emb_cpu + w * aux_cpu, dim=-1)

    class_names = emb_names or list(cfg.metainfo['classes'])
    novel_names = list(cfg.novel_classes)
    novel_indices = {class_names.index(n) for n in novel_names if n in class_names}
    novel_idx_list = sorted(novel_indices)
    novel_idx_t = torch.tensor(novel_idx_list, device=args.device, dtype=torch.long)

    det_model = init_detector(cfg, str(args.checkpoint), device=args.device)
    det_model.eval()
    clip_model, preprocess, tokenizer = g.load_remoteclip(
        args.model_name, args.remoteclip_ckpt, args.device)
    cls_emb = emb_cpu.to(args.device)
    bg_emb = g.encode_bg_prompts(clip_model, tokenizer, args.bg_prompts, args.device)
    all_emb = torch.cat([cls_emb, bg_emb], dim=0)
    num_cls = cls_emb.shape[0]

    images = unlabeled_coco['images']
    if args.max_images > 0:
        images = images[:args.max_images]
    if args.num_shards > 1:
        images = images[args.shard_idx::args.num_shards]
        print(f'R2 shard {args.shard_idx}/{args.num_shards}: {len(images)} imgs')

    cands_by_img: dict[int, list[dict[str, Any]]] = {}
    processed_ids: set[int] = set()

    full_emb_det = det_model.mgl_embeddings.clone() if args.novel_only_pass else None

    for i, img_info in enumerate(images, 1):
        iid = int(img_info['id'])
        img_path = args.img_prefix / img_info['file_name']
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        ih, iw = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        processed_ids.add(iid)

        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
            res = inference_detector(det_model, img_bgr)
        pred = res.pred_instances
        pb = pred.bboxes.detach().float().cpu()
        ps = pred.scores.detach().float().cpu()
        pl = pred.labels.detach().long().cpu()

        is_base = torch.tensor([int(l) not in novel_indices for l in pl], dtype=torch.bool)
        hb_idx = (is_base & (ps >= args.base_score_thr)).nonzero(as_tuple=False).flatten()
        dn_b_list = [pb[(~is_base) & (ps >= args.novel_det_thr)]]
        dn_s_list = [ps[(~is_base) & (ps >= args.novel_det_thr)]]
        dn_l_list = [pl[(~is_base) & (ps >= args.novel_det_thr)]]

        if args.novel_only_pass:
            det_model.set_text_embeddings(full_emb_det[novel_idx_list])
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
                nres = inference_detector(det_model, img_bgr)
            np_inst = nres.pred_instances
            nb_o = np_inst.bboxes.detach().float().cpu()
            ns_o = np_inst.scores.detach().float().cpu()
            nl_o = torch.tensor([novel_idx_list[int(x)] for x in np_inst.labels.detach().long().cpu().tolist()], dtype=torch.long)
            m_o = ns_o >= args.novel_det_thr
            if m_o.any():
                dn_b_list.append(nb_o[m_o]); dn_s_list.append(ns_o[m_o]); dn_l_list.append(nl_o[m_o])
            if args.flip_tta:
                img_flip = cv2.flip(img_bgr, 1)
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
                    fres = inference_detector(det_model, img_flip)
                fp_inst = fres.pred_instances
                fb_o = fp_inst.bboxes.detach().float().cpu()
                fs_o = fp_inst.scores.detach().float().cpu()
                fl_o = torch.tensor([novel_idx_list[int(x)] for x in fp_inst.labels.detach().long().cpu().tolist()], dtype=torch.long)
                m_f = fs_o >= args.novel_det_thr
                if m_f.any():
                    fb = fb_o[m_f].clone()
                    x1f, x2f = iw - fb[:, 2], iw - fb[:, 0]
                    fb[:, 0], fb[:, 2] = x1f, x2f
                    dn_b_list.append(fb); dn_s_list.append(fs_o[m_f]); dn_l_list.append(fl_o[m_f])
            det_model.set_text_embeddings(full_emb_det)

        dn_b = torch.cat(dn_b_list, dim=0) if dn_b_list else torch.zeros((0, 4))
        dn_s = torch.cat(dn_s_list, dim=0) if dn_s_list else torch.zeros((0,))
        dn_l = torch.cat(dn_l_list, dim=0) if dn_l_list else torch.zeros((0,), dtype=torch.long)

        if not args.novel_only_pass and len(dn_b) > 0 and len(hb_idx) > 0:
            ious = box_iou(dn_b, pb[hb_idx])
            sup = ((ious >= args.suppress_nov_by_base_iou)
                   & (ps[hb_idx].unsqueeze(0) >= dn_s.unsqueeze(1))).any(dim=1)
            dn_b, dn_s, dn_l = dn_b[~sup], dn_s[~sup], dn_l[~sup]
        if len(dn_b) > 0:
            kn = batched_nms(dn_b, dn_s, dn_l, args.nms_iou)[:args.max_proposals_per_img]
            dn_b, dn_s, dn_l = dn_b[kn], dn_s[kn], dn_l[kn]
        if len(hb_idx) > 0:
            kb = batched_nms(pb[hb_idx], ps[hb_idx], pl[hb_idx], args.nms_iou)
            hb_idx = hb_idx[kb]

        items = []
        for idx in hb_idx.tolist():
            items.append({'xyxy': pb[idx].tolist(), 'det_score': float(ps[idx]), 'det_cls': int(pl[idx]), 'kind': 'high_base'})
        for b_i, s_i, l_i in zip(dn_b.tolist(), dn_s.tolist(), dn_l.tolist()):
            items.append({'xyxy': b_i, 'det_score': float(s_i), 'det_cls': int(l_i), 'kind': 'det_novel'})

        if not getattr(args, 'no_rescue', False):
            used_mask = torch.zeros(len(pb), dtype=torch.bool)
            if len(hb_idx) > 0:
                used_mask[hb_idx] = True
            res_idx = ((~used_mask) & (ps >= args.rescue_det_thr)).nonzero(as_tuple=False).flatten()
            if len(res_idx) > 0:
                rb = pb[res_idx]
                bw, bh = rb[:, 2] - rb[:, 0], rb[:, 3] - rb[:, 1]
                res_idx = res_idx[torch.minimum(bw, bh) >= args.min_box_px]
            if len(res_idx) > 0 and items:
                exist_t = torch.tensor([x['xyxy'] for x in items], dtype=torch.float32)
                mi = box_iou(pb[res_idx], exist_t).amax(dim=1)
                res_idx = res_idx[mi < 0.65]
            if len(res_idx) > 0:
                rk = nms(pb[res_idx], ps[res_idx], 0.7)[:max(10, args.max_proposals_per_img - len(dn_b))]
                for idx in res_idx[rk].tolist():
                    items.append({'xyxy': pb[idx].tolist(), 'det_score': float(ps[idx]), 'det_cls': int(pl[idx]), 'kind': 'rescue'})

        if not items:
            continue
        cb = g.clip_xyxy(np.asarray([x['xyxy'] for x in items], dtype=np.float32), iw, ih)
        img_feats = g.score_crops_multiscale(
            clip_model, preprocess, img_rgb, cb, args.pad_ratios, args.clip_batch_size, args.device)
        sim_all = img_feats @ all_emb.T
        probs_all = torch.softmax(args.logit_scale * sim_all, dim=-1)
        probs_fg = torch.softmax(args.logit_scale * sim_all[:, :num_cls], dim=-1)
        top_all_idx = probs_all.argmax(dim=-1)
        top_fg_idx = probs_fg.argmax(dim=-1)
        max_bg_prob = probs_all[:, num_cls:].amax(dim=-1)
        nov_probs = probs_all[:, novel_idx_t]
        best_loc = nov_probs.argmax(dim=-1)
        best_np = nov_probs.gather(1, best_loc.unsqueeze(-1)).squeeze(-1)
        best_nc = novel_idx_t[best_loc]
        fg_nov_probs = probs_fg[:, novel_idx_t]
        fg_best_loc = fg_nov_probs.argmax(dim=-1)
        fg_best_np = fg_nov_probs.gather(1, fg_best_loc.unsqueeze(-1)).squeeze(-1)

        out_cands = []
        for k, it in enumerate(items):
            top_i = int(top_all_idx[k].item())
            top_fg_i = int(top_fg_idx[k].item())
            dcls = int(it['det_cls'])
            out_cands.append({
                'xyxy': cb[k].tolist(),
                'det_score': float(it['det_score']),
                'det_cls': dcls,
                'kind': it['kind'],
                'top_is_novel': top_i in novel_indices,
                'top_is_bg': top_i >= num_cls,
                'fg_top_is_novel': top_fg_i in novel_indices,
                'best_novel_cls': int(best_nc[k].item()),
                'best_novel_prob': float(best_np[k].item()),
                'fg_best_novel_prob': float(fg_best_np[k].item()),
                'self_cls_prob': float(probs_all[k, dcls].item()),
                'fg_self_prob': float(probs_fg[k, dcls].item()),
                'max_bg_prob': float(max_bg_prob[k].item()),
            })
        cands_by_img[iid] = out_cands

        if i % 250 == 0 or i == len(images):
            print(f'  [r2 shard {args.shard_idx}] [{i}/{len(images)}] done', flush=True)

    if args.raw_cache is not None:
        args.raw_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'class_names': class_names,
            'novel_indices': novel_idx_list,
            'processed_img_ids': sorted(processed_ids),
            'cands_by_img': cands_by_img,
        }, args.raw_cache)

    export_r2(unlabeled_coco, cands_by_img, class_names, novel_indices,
              cat_name_to_id, args, processed_ids)
    if args.eval_gt_ann is not None:
        g.eval_pseudo_vs_gt(args.eval_gt_ann, args.out_json, class_names, novel_indices)


if __name__ == '__main__':
    main()
