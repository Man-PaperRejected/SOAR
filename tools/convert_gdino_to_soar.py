#!/usr/bin/env python3
"""Transfer shape-matching pretrained weights from MMDet GroundingDINO-Swin-T
into SOARDINO (backbone, neck, encoder/decoder compatible layers, reg_branches).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from mmengine.config import Config
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--src', type=Path,
        default=REPO_ROOT / 'work_dirs/soar/pretrained/groundingdino_swint_ogc_mmdet-822d7e9d.pth')
    parser.add_argument(
        '--config', type=Path,
        default=REPO_ROOT / 'configs/soar_swint_dior_stage1.py')
    parser.add_argument(
        '--out', type=Path,
        default=REPO_ROOT / 'work_dirs/soar/pretrained/soar_init_from_gdino_swint.pth')
    args = parser.parse_args()

    register_all_modules()
    import soar  # noqa: F401

    cfg = Config.fromfile(str(args.config))
    cfg.model.backbone.init_cfg = None
    model = MODELS.build(cfg.model)
    target_sd = model.state_dict()

    raw = torch.load(str(args.src), map_location='cpu')
    src_sd = raw.get('state_dict', raw)

    mapped = {}
    matched_prefixes = {}
    skipped = []
    for k, v in src_sd.items():
        if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape):
            mapped[k] = v
            pref = k.split('.')[0]
            matched_prefixes[pref] = matched_prefixes.get(pref, 0) + 1
        else:
            skipped.append(k)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': mapped, 'meta': {'source': str(args.src)}}, str(args.out))
    print(f'Saved {len(mapped)} matched tensors (skipped {len(skipped)} src keys, '
          f'target total {len(target_sd)}) -> {args.out}')
    print('Matched by top-level module:', sorted(matched_prefixes.items()))


if __name__ == '__main__':
    main()
