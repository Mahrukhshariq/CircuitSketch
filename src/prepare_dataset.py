"""Convert the Digitize-HCD COCO annotations to YOLO format and make splits.

Usage:
    python src/prepare_dataset.py --src /path/to/extracted/Digitize-HCD \
        --out datasets/digitize_hcd --max-size 1280

What it does (step by step):
1. Searches --src recursively for COCO JSON files (any .json that has
   "images", "annotations" and "categories" keys) and for image files.
   This makes it robust to the exact folder names inside the Mendeley zip.
2. Maps COCO category ids -> YOLO class ids 0..K-1 (categories that have no
   annotations, e.g. a dummy super-category, are dropped).
3. Converts every COCO box [x_min, y_min, width, height] (pixels) to YOLO
   [x_center, y_center, width, height] normalised by the image size.
4. Randomly splits images into train / val / test with a fixed seed.
5. Optionally down-scales images so the longest side <= --max-size. Labels are
   normalised, so they do not change. The 600-dpi scans are huge; resizing
   makes training faster and the dataset small enough to put on GitHub.
6. Writes data.yaml (for Ultralytics), classes.txt, a split manifest CSV
   (provenance: which original file went where) and class statistics.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from utils import IMG_EXTS


def find_coco_jsons(src):
    found = []
    for p in sorted(Path(src).rglob("*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if isinstance(d, dict) and {"images", "annotations", "categories"} <= d.keys():
            found.append((p, d))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder where the Mendeley zip was extracted")
    ap.add_argument("--out", default="datasets/digitize_hcd")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-size", type=int, default=1280, help="0 = keep original size")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    jsons = find_coco_jsons(src)
    if not jsons:
        raise SystemExit(f"No COCO json found under {src}")
    print("COCO files found:")
    for p, d in jsons:
        print(f"  {p}  images={len(d['images'])} anns={len(d['annotations'])}")

    # index every image file under src by its file name (and relative path)
    img_index = defaultdict(list)
    for p in src.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            img_index[p.name].append(p)
            img_index[p.name.lower()].append(p)

    # ---- merge all COCO files into one list of records ----
    cat_names = {}           # coco category id -> name (from first file that defines it)
    records = []             # one per image: dict(path, width, height, anns=[(cat_name, bbox)])
    missing = 0
    for _, d in jsons:
        local_cats = {c["id"]: c["name"].strip() for c in d["categories"]}
        cat_names.update({k: v for k, v in local_cats.items() if k not in cat_names})
        anns_by_img = defaultdict(list)
        for a in d["annotations"]:
            anns_by_img[a["image_id"]].append((local_cats[a["category_id"]], a["bbox"]))
        for im in d["images"]:
            name = Path(im["file_name"]).name
            cands = img_index.get(name) or img_index.get(name.lower())
            if not cands:
                missing += 1
                continue
            records.append(dict(path=cands[0], width=im.get("width"),
                                height=im.get("height"), anns=anns_by_img.get(im["id"], [])))
    if missing:
        print(f"WARNING: {missing} images listed in JSON were not found on disk (skipped)")

    # classes = categories that actually have annotations, in COCO id order
    used = Counter(c for r in records for c, _ in r["anns"])
    class_names = [n for _, n in sorted(cat_names.items()) if used[n] > 0]
    class_names = list(dict.fromkeys(class_names))  # de-duplicate, keep order
    cls_id = {n: i for i, n in enumerate(class_names)}
    print(f"{len(class_names)} classes: {class_names}")

    # ---- split ----
    random.seed(args.seed)
    random.shuffle(records)
    n = len(records)
    n_test, n_val = int(n * args.test), int(n * args.val)
    splits = {"test": records[:n_test], "val": records[n_test:n_test + n_val],
              "train": records[n_test + n_val:]}

    manifest, counts = [], {s: Counter() for s in splits}
    size_mismatch = 0
    used_names = set()
    for split, recs in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            img = cv2.imread(str(r["path"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if img is None:
                print("could not read", r["path"])
                continue
            h, w = img.shape[:2]
            W, H = r["width"] or w, r["height"] or h  # size the annotator used
            if (W, H) != (w, h):
                size_mismatch += 1
            # unique output name
            stem = r["path"].stem
            while stem in used_names:
                stem += "_dup"
            used_names.add(stem)

            lines = []
            for cname, (x, y, bw, bh) in r["anns"]:
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(W), x + bw), min(float(H), y + bh)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue  # degenerate box
                xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                lines.append(f"{cls_id[cname]} {xc:.6f} {yc:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                counts[split][cname] += 1

            scale = args.max_size / max(h, w) if args.max_size and max(h, w) > args.max_size else 1.0
            if scale < 1.0:
                img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            manifest.append([split, f"{stem}.jpg", str(r["path"].relative_to(src)), len(lines)])

    if size_mismatch:
        print(f"WARNING: {size_mismatch} images differ in size from the JSON width/height. "
              "Check a few with src/visualize_labels.py!")

    # ---- write metadata ----
    data_yaml = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                 "test": "images/test", "names": {i: n for i, n in enumerate(class_names)}}
    with open(out / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    (out / "classes.txt").write_text("\n".join(class_names))
    with open(out / "split_manifest.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "file", "original_file", "num_boxes"])
        wr.writerows(manifest)
    with open(out / "class_counts.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "train", "val", "test", "total"])
        for c in class_names:
            t = [counts[s][c] for s in ("train", "val", "test")]
            wr.writerow([c, *t, sum(t)])

    print("\nImages per split:", {s: len(v) for s, v in splits.items()})
    print(f"{'class':<18}{'train':>7}{'val':>6}{'test':>6}")
    for c in class_names:
        print(f"{c:<18}{counts['train'][c]:>7}{counts['val'][c]:>6}{counts['test'][c]:>6}")
    print(f"\nWrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
