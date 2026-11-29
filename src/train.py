"""Fine-tune a COCO-pretrained YOLO model on the circuit-symbol dataset.

Transfer learning: the backbone already knows generic visual features (edges,
corners, shapes) from COCO; we replace the 80-class detection head with a
17-class head and train the whole network on our data.

Usage (Colab GPU):
    python src/train.py --data datasets/digitize_hcd/data.yaml --model yolo11s.pt \
        --imgsz 1024 --epochs 60 --batch 8 --name y11s_1024

    # class-balancing experiment: repeat training images that contain rare classes
    python src/train.py ... --oversample-rare 3 --name y11s_1024_balanced

Outputs go to runs/detect/<name>/ (best.pt, results.csv, PR curves, confusion
matrix ...). The best weights are also copied to models/<name>.pt
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

from utils import label_path_for, list_images


def make_oversampled_list(data_yaml, repeats):
    """Write a train list where images containing a rare class appear `repeats` times.
    A class is 'rare' if it has fewer instances than the median class."""
    d = yaml.safe_load(open(data_yaml))
    root = Path(d["path"])
    imgs = list_images(root / d["train"])
    per_img, counts = {}, Counter()
    for p in imgs:
        lp = label_path_for(p)
        cls = {int(l.split()[0]) for l in lp.read_text().splitlines() if l.strip()} if lp.exists() else set()
        per_img[p] = cls
        for l in (lp.read_text().splitlines() if lp.exists() else []):
            if l.strip():
                counts[int(l.split()[0])] += 1
    median = sorted(counts.values())[len(counts) // 2]
    rare = {c for c, n in counts.items() if n < median}
    lines = []
    for p, cls in per_img.items():
        lines += [str(p.resolve())] * (repeats if cls & rare else 1)
    lst = root / f"train_oversampled_x{repeats}.txt"
    lst.write_text("\n".join(lines))
    new_yaml = root / f"data_oversampled_x{repeats}.yaml"
    d2 = dict(d, train=str(lst))
    yaml.safe_dump(d2, open(new_yaml, "w"), sort_keys=False)
    print(f"rare classes (< median {median}): {sorted(rare)}; train list {len(imgs)} -> {len(lines)}")
    return str(new_yaml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=15, help="early stopping on val mAP")
    ap.add_argument("--name", default="y11s_1024")
    ap.add_argument("--oversample-rare", type=int, default=0)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    data = make_oversampled_list(args.data, args.oversample_rare) if args.oversample_rare > 1 else args.data

    model = YOLO(args.model)  # COCO-pretrained weights
    model.train(
        data=data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        patience=args.patience, name=args.name, device=args.device, workers=args.workers,
        seed=42, deterministic=True, plots=True, exist_ok=True,
        # augmentation suited to scanned/photographed line drawings
        hsv_h=0.0, hsv_s=0.2, hsv_v=0.4,   # little colour change: drawings are grey/blue ink
        degrees=5.0, translate=0.1, scale=0.4,
        fliplr=0.5, flipud=0.0,            # horizontal flip keeps symbols valid
        mosaic=1.0, close_mosaic=10,
    )
    best = Path(model.trainer.best)
    Path("models").mkdir(exist_ok=True)
    shutil.copy(best, Path("models") / f"{args.name}.pt")
    print(f"best weights: {best}  (copied to models/{args.name}.pt)")


if __name__ == "__main__":
    main()
