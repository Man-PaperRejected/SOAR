#!/usr/bin/env python3
"""Prepare leak-free DOTA 11+4 COCO JSONs and DIOR/DOTA ZSD unseen val JSONs.

Sources: /data/Dataset/DOTA_DIOR/DD/annotations/mix/*.json (never modified).
Outputs: work_dirs/soar/data/{dior,dota}/*.json
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MIX_DIR = Path('/data/Dataset/DOTA_DIOR/DD/annotations/mix')
OUT_DIOR = REPO_ROOT / 'work_dirs/soar/data/dior'
OUT_DOTA = REPO_ROOT / 'work_dirs/soar/data/dota'

DIOR_NOVEL = ['airport', 'basketball-court', 'ground-track-field', 'windmill']
DOTA_NOVEL = ['swimming-pool', 'helicopter', 'basketball-court', 'ground-track-field']


def remap_to_categories(src: dict, target_cats: list[dict],
                        keep_annotations: bool = True,
                        allowed_names: set[str] | None = None) -> dict:
    src_id_to_name = {c['id']: c['name'] for c in src['categories']}
    tgt_name_to_id = {c['name']: c['id'] for c in target_cats}
    anns = []
    if keep_annotations:
        for ann in src['annotations']:
            name = src_id_to_name.get(ann['category_id'])
            if name not in tgt_name_to_id:
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            item = dict(ann)
            item['category_id'] = tgt_name_to_id[name]
            anns.append(item)
    return {
        'info': src.get('info', {}),
        'licenses': src.get('licenses', []),
        'categories': target_cats,
        'images': src['images'],
        'annotations': anns,
    }


def make_cat_list(names: list[str]) -> list[dict]:
    return [{'id': i + 1, 'name': n, 'supercategory': 'object'}
            for i, n in enumerate(names)]


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    cats = {c['id']: c['name'] for c in data['categories']}
    cnt = Counter(cats[a['category_id']] for a in data['annotations'])
    print(f'wrote {path.relative_to(REPO_ROOT)}: imgs={len(data["images"])}, '
          f'anns={len(data["annotations"])}, cats={len(cats)}, '
          f'present={sum(1 for v in cnt.values() if v > 0)}')


def main() -> None:
    # 1. DIOR ZSD unseen val (4 novel classes in DIOR_NOVEL order)
    dior_val_unseen = json.loads((MIX_DIR / 'dior_val_unseen.json').read_text())
    dior_novel_cats = make_cat_list(DIOR_NOVEL)
    save_json(
        OUT_DIOR / 'dior_val_zsd_unseen.json',
        remap_to_categories(dior_val_unseen, dior_novel_cats, keep_annotations=True))

    # 2. DOTA 11+4 splits under canonical 15-class schema (matches mgl_dota_15.json)
    dota_train_full = json.loads((MIX_DIR / 'dota_train.json').read_text())
    dota_cat_names = [c['name'] for c in dota_train_full['categories']]
    dota_all_cats = make_cat_list(dota_cat_names)
    dota_base_names = set(dota_cat_names) - set(DOTA_NOVEL)

    dota_seen = json.loads((MIX_DIR / 'dota_train_seen.json').read_text())
    dota_unseen = json.loads((MIX_DIR / 'dota_train_unseen.json').read_text())
    dota_c = json.loads((MIX_DIR / 'dota_train_C.json').read_text())
    dota_val_full = json.loads((MIX_DIR / 'dota_val.json').read_text())
    dota_val_unseen = json.loads((MIX_DIR / 'dota_val_unseen.json').read_text())

    # Labeled base: strictly 11 base classes, 0 novel leakage
    dota_labeled = remap_to_categories(
        dota_seen, dota_all_cats, keep_annotations=True, allowed_names=dota_base_names)
    save_json(OUT_DOTA / 'dota_labeled_base.json', dota_labeled)

    # Unlabeled pool: unseen + C images with all annotations stripped
    seen_img_ids = {img['id'] for img in dota_seen['images']}
    unlabeled_imgs = {}
    for img in dota_unseen['images'] + dota_c['images']:
        assert img['id'] not in seen_img_ids, f'leakage image {img["id"]}'
        unlabeled_imgs[img['id']] = img
    dota_unlabeled = {
        'info': dota_train_full.get('info', {}),
        'licenses': dota_train_full.get('licenses', []),
        'categories': dota_all_cats,
        'images': list(unlabeled_imgs.values()),
        'annotations': [],
    }
    save_json(OUT_DOTA / 'dota_unlabeled.json', dota_unlabeled)

    # Val GZSD (15 classes) & ZSD unseen (4 novel classes)
    save_json(
        OUT_DOTA / 'dota_val_gzsd.json',
        remap_to_categories(dota_val_full, dota_all_cats, keep_annotations=True))
    save_json(
        OUT_DOTA / 'dota_val_zsd_unseen.json',
        remap_to_categories(dota_val_unseen, make_cat_list(DOTA_NOVEL), keep_annotations=True))


if __name__ == '__main__':
    main()
