"""Dataset inspection: class distribution, box sizes and labelled sample images.

Usage:
    python src/dataset_stats.py --data datasets/digitize_hcd/data.yaml --out results/dataset_stats

Run this right after conversion and LOOK at the samples: if the boxes do not
sit on the symbols, the conversion is wrong and nothing after it will work.
Also use it on your own test set to double-check your annotations.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from utils import draw_boxes, label_path_for, list_images, load_class_names, read_yolo_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/dataset_stats")
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = load_class_names(args.data)
    d = yaml.safe_load(open(args.data))
    root = Path(d.get("path", Path(args.data).parent))

    counts, rel_sizes, n_imgs = {}, [], {}
    for split in ("train", "val", "test"):
        if split not in d or not d[split]:
            continue
        c = Counter()
        imgs = list_images(root / d[split])
        n_imgs[split] = len(imgs)
        for p in imgs:
            for line in label_path_for(p).read_text().splitlines() if label_path_for(p).exists() else []:
                v = line.split()
                c[int(v[0])] += 1
                rel_sizes.append((float(v[3]) * float(v[4])) ** 0.5)  # sqrt(area) relative to image
        counts[split] = c

    # class distribution bar chart (stacked by split)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bottom = [0] * len(names)
    for split, c in counts.items():
        vals = [c[i] for i in range(len(names))]
        ax.bar(names, vals, bottom=bottom, label=f"{split} ({n_imgs[split]} imgs)")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("instances")
    ax.set_title("Instances per class")
    ax.legend()
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)
    plt.close()

    # box size histogram
    if rel_sizes:
        plt.figure(figsize=(6, 4))
        plt.hist(rel_sizes, bins=50)
        plt.xlabel("box size  (sqrt(w*h), fraction of image)")
        plt.ylabel("count")
        plt.title("Symbol size distribution")
        plt.tight_layout()
        plt.savefig(out / "box_sizes.png", dpi=150)
        plt.close()

    # labelled sample images
    split0 = next(iter(counts))
    imgs = list_images(root / d[split0])
    random.seed(0)
    for p in random.sample(imgs, min(args.samples, len(imgs))):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        cls, boxes = read_yolo_labels(label_path_for(p), w, h)
        draw_boxes(img, boxes, [names[c] for c in cls], (0, 160, 0))
        cv2.imwrite(str(out / f"sample_{p.stem}.jpg"), img)

    total = Counter()
    for c in counts.values():
        total.update(c)
    print("images:", n_imgs)
    for i, n in enumerate(names):
        print(f"  {n:<18}{total[i]:>6}")
    if rel_sizes:
        print(f"median symbol size = {sorted(rel_sizes)[len(rel_sizes)//2]*100:.1f}% of image side")
    print("saved plots + samples to", out)


if __name__ == "__main__":
    main()
