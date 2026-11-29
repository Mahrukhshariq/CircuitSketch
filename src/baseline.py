"""Baseline: the pretrained COCO YOLO model used directly, WITHOUT fine-tuning.

COCO has 80 everyday classes (person, car, clock, ...) and none of our 17 circuit
symbols, so class-aware precision / recall / mAP are 0 by definition. To make the
baseline more informative we ALSO compute a class-agnostic score: does the COCO
model at least put *some* box on the symbols (any class, IoU >= 0.5)?

Usage:
    python src/baseline.py --data datasets/digitize_hcd/data.yaml --split test \
        --model yolo11s.pt --out results/baseline_digitize
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from utils import draw_boxes, greedy_match, label_path_for, list_images, load_class_names, read_yolo_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="yolo11s.pt", help="pretrained COCO weights")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results/baseline")
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = load_class_names(args.data)
    d = yaml.safe_load(open(args.data))
    root = Path(d.get("path", Path(args.data).parent))
    imgs = list_images(root / d[args.split])
    model = YOLO(args.model)

    coco_classes = Counter()
    tp = n_pred = n_gt = 0
    for k, p in enumerate(imgs):
        res = model.predict(str(p), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        img = res.orig_img
        h, w = img.shape[:2]
        gt_cls, gt_boxes = read_yolo_labels(label_path_for(p), w, h)
        pb = res.boxes.xyxy.cpu().numpy()
        pc = res.boxes.conf.cpu().numpy()
        pcls = res.boxes.cls.cpu().numpy().astype(int)
        coco_classes.update(res.names[c] for c in pcls)
        matches = greedy_match(gt_boxes, pb, pc, 0.5)
        tp += sum(1 for _, g, _ in matches if g >= 0)
        n_pred += len(pb)
        n_gt += len(gt_boxes)
        if k < args.examples:
            vis = img.copy()
            draw_boxes(vis, gt_boxes, [names[c] for c in gt_cls], (0, 160, 0), 1)
            draw_boxes(vis, pb, [f"{res.names[c]} {s:.2f}" for c, s in zip(pcls, pc)], (0, 0, 220), 2)
            cv2.imwrite(str(out / f"baseline_{p.stem}.jpg"), vis)

    summary = {
        "model": args.model, "data": args.data, "split": args.split, "images": len(imgs),
        "gt_symbols": n_gt, "predictions": n_pred,
        "class_aware": {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0,
                        "note": "COCO classes do not include any circuit symbol"},
        "class_agnostic_iou50": {
            "precision": round(tp / n_pred, 4) if n_pred else 0.0,
            "recall": round(tp / n_gt, 4) if n_gt else 0.0},
        "coco_classes_predicted": dict(coco_classes.most_common(15)),
    }
    json.dump(summary, open(out / "baseline_metrics.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("example images (green = ground truth, red = COCO model) saved to", out)


if __name__ == "__main__":
    main()
