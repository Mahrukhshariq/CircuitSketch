"""Build the "engineered" robustness test sets required by the course guidelines.

Takes a labelled test split and creates one corrupted copy per corruption type,
moving the bounding boxes together with the image when the geometry changes
(rotation / perspective). Each corruption becomes its own small YOLO dataset so
we can report mAP per corruption and see which conditions hurt the model most.

Usage:
    python src/make_engineered_set.py --data datasets/digitize_hcd/data.yaml --split test \
        --out datasets/engineered
    # optionally also corrupt your own photos:
    python src/make_engineered_set.py --data datasets/own_test/data.yaml --split test \
        --out datasets/engineered_own

Result: datasets/engineered/<corruption>/data.yaml for every corruption below.
"""
import argparse
from pathlib import Path

import warnings

import albumentations as A
import cv2
import numpy as np
import yaml

from utils import label_path_for, list_images

warnings.filterwarnings("ignore", message="Got processor for bboxes")
WHITE = (255, 255, 255)

# Each entry: name -> albumentations transform applied with p=1 (always).
CORRUPTIONS = {
    "motion_blur":   A.MotionBlur(blur_limit=(9, 13), p=1),
    "gaussian_blur": A.GaussianBlur(blur_limit=(7, 9), p=1),
    "rotate_15":     A.Rotate(limit=(-15, 15), border_mode=cv2.BORDER_CONSTANT, fill=WHITE, p=1),
    "perspective":   A.Perspective(scale=(0.05, 0.09), fit_output=True,
                                   border_mode=cv2.BORDER_CONSTANT, fill=WHITE, p=1),
    "shadow":        A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2),
                                    shadow_dimension=6, p=1),
    "low_light":     A.Compose([A.RandomBrightnessContrast(brightness_limit=(-0.45, -0.35),
                                                           contrast_limit=(-0.3, -0.2), p=1),
                                A.GaussNoise(std_range=(0.04, 0.06), p=1)]),
    "noise":         A.GaussNoise(std_range=(0.10, 0.15), p=1),
    "jpeg_low_q":    A.ImageCompression(quality_range=(10, 20), p=1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="datasets/engineered")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = yaml.safe_load(open(args.data))
    root = Path(d.get("path", Path(args.data).parent))
    imgs = list_images(root / d[args.split])
    print(f"{len(imgs)} source images")

    for name, tf in CORRUPTIONS.items():
        aug = A.Compose([tf], seed=args.seed,
                        bbox_params=A.BboxParams(format="yolo", label_fields=["cls"],
                                                 min_visibility=0.3, clip=True))
        out = Path(args.out) / name
        (out / "images" / "test").mkdir(parents=True, exist_ok=True)
        (out / "labels" / "test").mkdir(parents=True, exist_ok=True)
        n_box = 0
        for p in imgs:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            cls, boxes = [], []
            lp = label_path_for(p)
            for line in (lp.read_text().splitlines() if lp.exists() else []):
                v = line.split()
                cls.append(int(v[0]))
                boxes.append([float(x) for x in v[1:5]])
            r = aug(image=img, bboxes=np.array(boxes).reshape(-1, 4), cls=cls)
            cv2.imwrite(str(out / "images" / "test" / f"{p.stem}.jpg"),
                        cv2.cvtColor(r["image"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [f"{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}"
                     for c, b in zip(r["cls"], r["bboxes"])]
            (out / "labels" / "test" / f"{p.stem}.txt").write_text("\n".join(lines))
            n_box += len(lines)
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/test", "val": "images/test",
                        "test": "images/test", "names": d["names"]},
                       open(out / "data.yaml", "w"), sort_keys=False)
        print(f"  {name:<14} {len(imgs)} images, {n_box} boxes -> {out}")


if __name__ == "__main__":
    main()
