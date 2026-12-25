#!/usr/bin/env python3
"""Build a stratified Fast-Val subset from DIOR full COCO validation annotations."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a stratified Fast-Val subset from DIOR GZSD validation annotations."
    )
    parser.add_argument(
        "--gzsd-ann",
        type=Path,
        default=Path("work_dirs/soar/data/dior/dior_val_gzsd.json"),
    )
    parser.add_argument(
        "--out-gzsd",
        type=Path,
        default=Path("work_dirs/soar/data/dior/dior_val_fast500.json"),
    )
    parser.add_argument(
        "--out-unseen",
        type=Path,
        default=Path("work_dirs/soar/data/dior/dior_val_fast_unseen.json"),
    )
    parser.add_argument("--target-size", type=int, default=500)
    parser.add_argument(
        "--novel-classes",
        nargs="+",
        default=["airport", "basketball-court", "ground-track-field", "windmill"],
    )
    parser.add_argument("--min-per-base", type=int, default=25)
    parser.add_argument("--min-per-novel", type=int, default=60)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    with args.gzsd_ann.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    cat_id_to_name = {cat["id"]: cat["name"] for cat in categories}
    cat_names = [cat["name"] for cat in categories]
    novel_set = set(args.novel_classes)
    unknown = sorted(novel_set - set(cat_names))
    if unknown:
        raise ValueError("novel classes not found in categories: {}".format(unknown))

    # image_id -> set of category names present in its annotations
    img_to_cats = {img["id"]: set() for img in images}
    for ann in annotations:
        img_id = ann["image_id"]
        if img_id in img_to_cats:
            img_to_cats[img_id].add(cat_id_to_name[ann["category_id"]])

    # category name -> deterministic shuffled candidate image ids
    class_to_imgs = {name: [] for name in cat_names}
    for img in images:
        for name in img_to_cats[img["id"]]:
            class_to_imgs[name].append(img["id"])
    for name in cat_names:
        class_to_imgs[name].sort()
        rng.shuffle(class_to_imgs[name])

    selected = set()
    counts = {name: 0 for name in cat_names}

    def add(img_id):
        selected.add(img_id)
        for name in img_to_cats[img_id]:
            counts[name] += 1

    def cover(name, minimum):
        if counts[name] >= minimum:
            return
        for img_id in class_to_imgs[name]:
            if counts[name] >= minimum:
                break
            if img_id not in selected:
                add(img_id)

    # 1) novel classes first, in the order given on the command line
    for name in args.novel_classes:
        cover(name, args.min_per_novel)
    # 2) base classes, counting already-selected images that contain them
    for name in sorted(set(cat_names) - novel_set):
        cover(name, args.min_per_base)

    # 3) fill or warn
    if len(selected) < args.target_size:
        remaining = sorted(img["id"] for img in images if img["id"] not in selected)
        rng.shuffle(remaining)
        for img_id in remaining[: args.target_size - len(selected)]:
            add(img_id)
    elif len(selected) > args.target_size:
        print(
            "[warn] selected {} images > target size {}; keeping the minimal covering set.".format(
                len(selected), args.target_size
            )
        )

    selected_anns = [ann for ann in annotations if ann["image_id"] in selected]
    selected_imgs = [img for img in images if img["id"] in selected]

    out_gzsd = {
        "images": selected_imgs,
        "annotations": selected_anns,
        "categories": categories,
    }
    novel_cat_ids = {cat["id"] for cat in categories if cat["name"] in novel_set}
    unseen_anns = [ann for ann in selected_anns if ann["category_id"] in novel_cat_ids]
    unseen_img_ids = {ann["image_id"] for ann in unseen_anns}
    out_unseen = {
        "images": [img for img in selected_imgs if img["id"] in unseen_img_ids],
        "annotations": unseen_anns,
        "categories": [cat for cat in categories if cat["id"] in novel_cat_ids],
    }
    for key in ("info", "licenses"):
        if key in data:
            out_gzsd[key] = data[key]
            out_unseen[key] = data[key]

    write_json(args.out_gzsd, out_gzsd)
    write_json(args.out_unseen, out_unseen)

    img_count = defaultdict(set)
    inst_count = defaultdict(int)
    for ann in selected_anns:
        name = cat_id_to_name[ann["category_id"]]
        img_count[name].add(ann["image_id"])
        inst_count[name] += 1

    print("source images   : {}".format(len(images)))
    print("selected images : {}".format(len(selected_imgs)))
    print("unseen images   : {}".format(len(out_unseen["images"])))
    print("annotations     : {}".format(len(selected_anns)))
    print("")
    print("{:<24}{:>10}{:>11}{:>7}".format("class", "img_count", "inst_count", "role"))
    for name in cat_names:
        role = "novel" if name in novel_set else "base"
        print(
            "{:<24}{:>10}{:>11}{:>7}".format(
                name, len(img_count[name]), inst_count[name], role
            )
        )
    missing = [name for name in cat_names if not img_count[name]]
    print("")
    print("missing classes : {}".format(len(missing)))
    if missing:
        print("missing names   : {}".format(", ".join(missing)))
    print("wrote           : {}".format(args.out_gzsd))
    print("wrote           : {}".format(args.out_unseen))


if __name__ == "__main__":
    main()
