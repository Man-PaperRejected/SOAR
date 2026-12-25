#!/usr/bin/env python3
"""Create leakage-safe DIOR splits for SOAR.

The source COCO files are treated as immutable. All category definitions keep
their original IDs and order so that labels have identical semantics in the
labeled, unlabeled, and validation datasets.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


DEFAULT_NOVEL = (
    'airport',
    'basketball-court',
    'ground-track-field',
    'windmill',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--train-ann',
        type=Path,
        default=Path(
            'Dataset/DOTA_DIOR/DD/annotations/mix/dior_train.json'))
    parser.add_argument(
        '--val-ann',
        type=Path,
        default=Path('Dataset/DOTA_DIOR/DD/annotations/mix/dior_val.json'))
    parser.add_argument(
        '--output-dir', type=Path, default=Path('work_dirs/soar_data'))
    parser.add_argument('--novel-classes', nargs='+', default=DEFAULT_NOVEL)
    parser.add_argument('--smoke-labeled-images', type=int, default=32)
    parser.add_argument('--smoke-unlabeled-images', type=int, default=16)
    parser.add_argument('--smoke-val-images', type=int, default=32)
    parser.add_argument('--seed', type=int, default=3407)
    return parser.parse_args()


def load_coco(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as handle:
        data = json.load(handle)
    required = {'images', 'annotations', 'categories'}
    missing = required.difference(data)
    if missing:
        raise KeyError(f'{path} is missing COCO keys: {sorted(missing)}')
    return data


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def annotations_by_image(data: Mapping) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for annotation in data['annotations']:
        grouped[annotation['image_id']].append(annotation)
    return grouped


def select_covering_images(
        data: Mapping,
        candidates: Iterable[int],
        target_categories: Sequence[int],
        limit: int,
        seed: int) -> list[int]:
    """Select a deterministic subset while greedily covering categories."""
    candidates = sorted(set(candidates))
    if limit <= 0 or limit > len(candidates):
        limit = len(candidates)
    grouped = annotations_by_image(data)
    image_categories = {
        image_id: {ann['category_id'] for ann in grouped.get(image_id, [])}
        for image_id in candidates
    }
    rng = random.Random(seed)
    shuffled = candidates[:]
    rng.shuffle(shuffled)
    selected: list[int] = []
    selected_set: set[int] = set()
    uncovered = set(target_categories)
    while uncovered and len(selected) < limit:
        best_id = None
        best_gain = 0
        for image_id in shuffled:
            if image_id in selected_set:
                continue
            gain = len(image_categories[image_id].intersection(uncovered))
            if gain > best_gain:
                best_id, best_gain = image_id, gain
        if best_id is None:
            break
        selected.append(best_id)
        selected_set.add(best_id)
        uncovered.difference_update(image_categories[best_id])
    for image_id in shuffled:
        if len(selected) >= limit:
            break
        if image_id not in selected_set:
            selected.append(image_id)
            selected_set.add(image_id)
    return selected


def subset_coco(
        data: Mapping,
        image_ids: Iterable[int],
        *,
        keep_category_ids: set[int] | None = None,
        strip_annotations: bool = False,
        split_name: str) -> dict:
    image_ids = set(image_ids)
    result = {
        key: copy.deepcopy(value)
        for key, value in data.items()
        if key not in {'images', 'annotations', 'categories'}
    }
    info = result.setdefault('info', {})
    if not isinstance(info, dict):
        info = {'source_info': info}
        result['info'] = info
    info['soar_split'] = split_name
    result['categories'] = copy.deepcopy(data['categories'])
    result['images'] = [
        copy.deepcopy(image) for image in data['images']
        if image['id'] in image_ids
    ]
    if strip_annotations:
        result['annotations'] = []
    else:
        result['annotations'] = [
            copy.deepcopy(annotation) for annotation in data['annotations']
            if annotation['image_id'] in image_ids and
            (keep_category_ids is None or
             annotation['category_id'] in keep_category_ids)
        ]
        result['info']['soar_bbox_sanitization'] = sanitize_bboxes(result)
    return result


def sanitize_bboxes(data: Mapping) -> dict[str, int]:
    """Clip COCO boxes to image boundaries and discard empty remnants."""
    image_map = {image['id']: image for image in data['images']}
    sanitized: list[dict] = []
    clipped = 0
    dropped = 0
    for annotation in data['annotations']:
        image = image_map[annotation['image_id']]
        x, y, width, height = annotation['bbox']
        x1 = min(max(float(x), 0.0), float(image['width']))
        y1 = min(max(float(y), 0.0), float(image['height']))
        x2 = min(max(float(x + width), 0.0), float(image['width']))
        y2 = min(max(float(y + height), 0.0), float(image['height']))
        new_width = x2 - x1
        new_height = y2 - y1
        if new_width <= 0 or new_height <= 0:
            dropped += 1
            continue
        new_bbox = [x1, y1, new_width, new_height]
        if any(abs(float(old) - new) > 1e-6
               for old, new in zip(annotation['bbox'], new_bbox)):
            clipped += 1
        annotation['bbox'] = new_bbox
        annotation['area'] = new_width * new_height
        sanitized.append(annotation)
    data['annotations'] = sanitized
    return {'clipped': clipped, 'dropped': dropped}


def category_histogram(data: Mapping) -> dict[str, int]:
    id_to_name = {cat['id']: cat['name'] for cat in data['categories']}
    counts = Counter(ann['category_id'] for ann in data['annotations'])
    return {id_to_name[cat_id]: counts.get(cat_id, 0)
            for cat_id in id_to_name}


def summarize(data: Mapping) -> dict:
    return {
        'images': len(data['images']),
        'annotations': len(data['annotations']),
        'categories': len(data['categories']),
        'category_histogram': category_histogram(data),
    }


def write_json(path: Path, data: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(',', ':'))
        handle.write('\n')
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    train = load_coco(args.train_ann)
    val = load_coco(args.val_ann)

    train_categories = [(cat['id'], cat['name'])
                        for cat in train['categories']]
    val_categories = [(cat['id'], cat['name']) for cat in val['categories']]
    if train_categories != val_categories:
        raise ValueError('Train/validation category IDs or order differ')
    name_to_id = {name: cat_id for cat_id, name in train_categories}
    missing_novel = set(args.novel_classes).difference(name_to_id)
    if missing_novel:
        raise ValueError(f'Novel classes absent from data: {missing_novel}')
    novel_ids = {name_to_id[name] for name in args.novel_classes}
    base_ids = set(name_to_id.values()).difference(novel_ids)

    grouped = annotations_by_image(train)
    base_image_ids = {
        image_id for image_id, annotations in grouped.items()
        if any(ann['category_id'] in base_ids for ann in annotations)
    }
    novel_image_ids = {
        image_id for image_id, annotations in grouped.items()
        if any(ann['category_id'] in novel_ids for ann in annotations)
    }
    # A disjoint protocol: images containing any novel object are fully
    # unlabeled, including mixed base/novel images. Pure-base images are the
    # only labeled source.
    labeled_ids = base_image_ids.difference(novel_image_ids)
    unlabeled_ids = novel_image_ids
    val_ids = {image['id'] for image in val['images']}

    labeled = subset_coco(
        train,
        labeled_ids,
        keep_category_ids=base_ids,
        split_name='dior_labeled_base')
    unlabeled = subset_coco(
        train,
        unlabeled_ids,
        strip_annotations=True,
        split_name='dior_unlabeled')
    validation = subset_coco(
        val, val_ids, split_name='dior_val_gzsd')

    smoke_labeled_ids = select_covering_images(
        train, labeled_ids, sorted(base_ids), args.smoke_labeled_images,
        args.seed)
    smoke_unlabeled_ids = select_covering_images(
        train, unlabeled_ids, sorted(novel_ids), args.smoke_unlabeled_images,
        args.seed + 1)
    smoke_val_ids = select_covering_images(
        val, val_ids, sorted(name_to_id.values()), args.smoke_val_images,
        args.seed + 2)
    smoke_labeled = subset_coco(
        train,
        smoke_labeled_ids,
        keep_category_ids=base_ids,
        split_name='smoke_labeled')
    smoke_unlabeled = subset_coco(
        train,
        smoke_unlabeled_ids,
        strip_annotations=True,
        split_name='smoke_unlabeled')
    smoke_val = subset_coco(
        val, smoke_val_ids, split_name='smoke_val')

    outputs = {
        'dior_labeled_base.json': labeled,
        'dior_unlabeled.json': unlabeled,
        'dior_val_gzsd.json': validation,
        'smoke_labeled.json': smoke_labeled,
        'smoke_unlabeled.json': smoke_unlabeled,
        'smoke_val.json': smoke_val,
    }
    for name, data in outputs.items():
        write_json(args.output_dir / name, data)

    hidden_unlabeled = subset_coco(
        train, smoke_unlabeled_ids, split_name='smoke_unlabeled_hidden_gt')
    manifest = {
        'format_version': 1,
        'seed': args.seed,
        'sources': {
            'train': {
                'path': str(args.train_ann),
                'sha256': sha256(args.train_ann),
            },
            'validation': {
                'path': str(args.val_ann),
                'sha256': sha256(args.val_ann),
            },
        },
        'category_order': [name for _, name in train_categories],
        'base_classes': [name for cat_id, name in train_categories
                         if cat_id in base_ids],
        'novel_classes': list(args.novel_classes),
        'policy': {
            'labeled': 'images with base annotations and no novel annotation',
            'unlabeled': 'images containing novel annotations; all GT removed',
            'mixed_images': 'unlabeled',
        },
        'outputs': {},
        'smoke_unlabeled_hidden_histogram': category_histogram(
            hidden_unlabeled),
    }
    for name, data in outputs.items():
        path = args.output_dir / name
        manifest['outputs'][name] = {
            **summarize(data),
            'sha256': sha256(path),
        }
    write_json(args.output_dir / 'manifest.json', manifest)

    print(json.dumps({
        'output_dir': str(args.output_dir),
        'base_classes': manifest['base_classes'],
        'novel_classes': manifest['novel_classes'],
        'outputs': {
            name: summarize(data) for name, data in outputs.items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
