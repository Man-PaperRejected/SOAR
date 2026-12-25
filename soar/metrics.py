"""Exact AP@0.5 GZSD / ZSD evaluation metrics with Harmonic Mean (Eq. 17)."""

from __future__ import annotations

import os.path as osp
import tempfile
from collections import OrderedDict
from typing import Dict, Optional, Sequence

import numpy as np
from mmdet.datasets.api_wrappers import COCO, COCOeval
from mmdet.evaluation.metrics import CocoMetric
from mmdet.registry import METRICS
from mmengine.fileio import load
from mmengine.logging import MMLogger


def compute_gzsd_summary(class_aps: Dict[str, float],
                         base_classes: Sequence[str],
                         novel_classes: Sequence[str]) -> Dict[str, float]:
    """Compute overall, base, novel mAP@0.5, Harmonic Mean (HM), and per-novel AP."""
    base_vals = [float(class_aps[c]) for c in base_classes
                 if c in class_aps and not np.isnan(class_aps[c])]
    novel_vals = [float(class_aps[c]) for c in novel_classes
                  if c in class_aps and not np.isnan(class_aps[c])]
    all_vals = base_vals + novel_vals
    map_all = sum(all_vals) / len(all_vals) if all_vals else 0.0
    map_base = sum(base_vals) / len(base_vals) if base_vals else 0.0
    map_novel = sum(novel_vals) / len(novel_vals) if novel_vals else 0.0
    denom = map_base + map_novel
    hm = (2.0 * map_base * map_novel / denom) if denom > 0.0 else 0.0
    summary = {
        'mAP50': map_all,
        'mAP50_base': map_base,
        'mAP50_novel': map_novel,
        'HM': hm,
    }
    for name in novel_classes:
        if name in class_aps and not np.isnan(class_aps[name]):
            summary[f'novel/{name}'] = float(class_aps[name])
    return summary


@METRICS.register_module()
class GZSDCocoMetric(CocoMetric):
    """CocoMetric computing EXACT AP@0.50 per class for GZSD Base/Novel/HM."""

    default_prefix: Optional[str] = None

    def __init__(self,
                 *args,
                 base_classes: Sequence[str] = (),
                 novel_classes: Sequence[str] = (),
                 **kwargs) -> None:
        kwargs.setdefault('classwise', True)
        super().__init__(*args, **kwargs)
        self.base_classes = tuple(base_classes)
        self.novel_classes = tuple(novel_classes)

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()
        gts, preds = zip(*results)

        tmp_dir = None
        if self.outfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            outfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            outfile_prefix = self.outfile_prefix

        try:
            if self._coco_api is None:
                coco_json_path = self.gt_to_coco_json(
                    gt_dicts=gts, outfile_prefix=outfile_prefix)
                self._coco_api = COCO(coco_json_path)

            if self.cat_ids is None:
                self.cat_ids = self._coco_api.get_cat_ids(
                    cat_names=self.dataset_meta['classes'])
            if self.img_ids is None:
                self.img_ids = self._coco_api.get_img_ids()

            result_files = self.results2json(preds, outfile_prefix)
            eval_results: Dict[str, float] = OrderedDict()
            if self.format_only:
                return eval_results

            for metric in self.metrics:
                if metric == 'proposal_fast':
                    continue
                iou_type = 'bbox' if metric == 'proposal' else metric
                if metric not in result_files:
                    continue
                try:
                    predictions = load(result_files[metric])
                    coco_dt = self._coco_api.loadRes(predictions)
                except IndexError:
                    logger.error('The testing results are empty.')
                    break

                coco_eval = COCOeval(self._coco_api, coco_dt, iou_type)
                coco_eval.params.catIds = self.cat_ids
                coco_eval.params.imgIds = self.img_ids
                coco_eval.params.maxDets = list(self.proposal_nums)
                coco_eval.params.iouThrs = self.iou_thrs
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

                eval_results[f'coco/{metric}_mAP'] = float(coco_eval.stats[0])
                eval_results[f'coco/{metric}_mAP_50'] = float(coco_eval.stats[1])
                eval_results[f'coco/{metric}_mAP_75'] = float(coco_eval.stats[2])

                # Exact AP@0.50 per class: precision[iou=0.5, :, cat, area=all, maxDets=last]
                precisions = coco_eval.eval['precision']
                iou50_idx = int(np.argmin(np.abs(coco_eval.params.iouThrs - 0.5)))
                class_ap50: Dict[str, float] = {}
                for idx, cat_id in enumerate(self.cat_ids):
                    nm = self._coco_api.loadCats(cat_id)[0]['name']
                    p = precisions[iou50_idx, :, idx, 0, -1]
                    p = p[p > -1]
                    ap = float(np.mean(p)) if p.size else float('nan')
                    class_ap50[nm] = ap
                    if self.classwise and not np.isnan(ap):
                        eval_results[f'coco/{metric}_mAP50_{nm}'] = ap

                if metric == 'bbox' and self.base_classes and self.novel_classes:
                    summary = compute_gzsd_summary(
                        class_ap50, self.base_classes, self.novel_classes)
                    for k, v in summary.items():
                        eval_results[f'gzsd/{k}'] = float(v)
                    logger.info(
                        f"[GZSD AP@0.50] mAP50={summary['mAP50']*100:.2f}% | "
                        f"base={summary['mAP50_base']*100:.2f}% | "
                        f"novel={summary['mAP50_novel']*100:.2f}% | "
                        f"HM={summary['HM']*100:.2f}%")
                    novel_str = ' '.join(
                        f"{c}={summary.get(f'novel/{c}', 0.0)*100:.2f}%"
                        for c in self.novel_classes)
                    logger.info(f'[GZSD Novel AP@0.50] {novel_str}')
            return eval_results
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()
