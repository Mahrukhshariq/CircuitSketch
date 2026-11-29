"""Error analysis: find and visualise correct and incorrect detections.

For every test image we match predictions (conf >= --conf) to ground truth
boxes at IoU >= 0.5 and put each into one of four groups:
    correct        right place, right class               (true positive)
    misclassified  right place (IoU>=0.5), WRONG class     (e.g. Diode -> Zener Diode)
    false_alarm    box where there is no symbol            (false positive)
    missed         ground-truth symbol nobody detected     (false negative)

Usage:
    python src/error_analysis.py --model models/y11s_1024.pt \
        --data datasets/own_test/data.yaml --out results/errors_own

Outputs:
    per_image.csv           counts per image (sorted worst first)
    confusions.csv          true class -> predicted class counts for misclassifications
    missed_by_class.csv     how many of each class were missed / found
    worst_*.jpg / best_*.jpg  annotated examples for the report and slides
        green = ground truth, blue = correct prediction, red = wrong prediction
    misclassified_crops.jpg grid of misclassified symbols with "true -> pred" captions
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from utils import box_iou, draw_boxes, label_path_for, list_images, load_class_names, read_yolo_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default="results/errors")
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = load_class_names(args.data)
    d = yaml.safe_load(open(args.data))
    root = Path(d.get("path", Path(args.data).parent))
    imgs = list_images(root / d[args.split])
    model = YOLO(args.model)

    rows, confusions, found, missed = [], Counter(), Counter(), Counter()
    crops, vis_cache = [], {}
    for p in imgs:
        res = model.predict(str(p), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        img = res.orig_img
        h, w = img.shape[:2]
        gcls, gbox = read_yolo_labels(label_path_for(p), w, h)
        pbox = res.boxes.xyxy.cpu().numpy()
        pcls = res.boxes.cls.cpu().numpy().astype(int)
        pconf = res.boxes.conf.cpu().numpy()

        # class-agnostic greedy matching (highest confidence first)
        iou = box_iou(pbox, gbox)
        used, status = set(), []
        for pi in np.argsort(-pconf):
            cand = [(iou[pi, gi], gi) for gi in range(len(gbox)) if gi not in used and iou[pi, gi] >= args.iou]
            if not cand:
                status.append((pi, "false_alarm", -1))
                continue
            _, gi = max(cand)
            used.add(gi)
            if pcls[pi] == gcls[gi]:
                status.append((pi, "correct", gi))
                found[names[gcls[gi]]] += 1
            else:
                status.append((pi, "misclassified", gi))
                confusions[(names[gcls[gi]], names[pcls[pi]])] += 1
                missed[names[gcls[gi]]] += 1
                x1, y1, x2, y2 = gbox[gi].astype(int)
                pad = 10
                crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                if crop.size:
                    crops.append((crop, f"{names[gcls[gi]]} -> {names[pcls[pi]]}"))
        miss_idx = [gi for gi in range(len(gbox)) if gi not in used]
        for gi in miss_idx:
            missed[names[gcls[gi]]] += 1

        c = Counter(s for _, s, _ in status)
        rows.append({"image": p.name, "gt": len(gbox), "correct": c["correct"],
                     "misclassified": c["misclassified"], "false_alarm": c["false_alarm"],
                     "missed": len(miss_idx),
                     "errors": c["misclassified"] + c["false_alarm"] + len(miss_idx)})

        # build visualisation
        vis = img.copy()
        draw_boxes(vis, gbox, [""] * len(gbox), (0, 170, 0), 3)          # GT: thick green
        for pi, s, gi in status:
            color = (220, 120, 0) if s == "correct" else (0, 0, 230)
            tag = f"{names[pcls[pi]]} {pconf[pi]:.2f}" + ("" if s == "correct" else f" [{s}]")
            draw_boxes(vis, pbox[pi:pi + 1], [tag], color, 2)
        for gi in miss_idx:
            draw_boxes(vis, gbox[gi:gi + 1], [f"MISSED {names[gcls[gi]]}"], (0, 0, 230), 2)
        vis_cache[p.name] = vis

    df = pd.DataFrame(rows).sort_values("errors", ascending=False)
    df.to_csv(out / "per_image.csv", index=False)
    pd.DataFrame([{"true": t, "predicted": pr, "count": n} for (t, pr), n in confusions.most_common()]
                 ).to_csv(out / "confusions.csv", index=False)
    pd.DataFrame([{"class": n, "found": found[n], "missed_or_misclassified": missed[n],
                   "recall@conf": round(found[n] / (found[n] + missed[n]), 3) if found[n] + missed[n] else None}
                  for n in names]).to_csv(out / "missed_by_class.csv", index=False)

    for name in df.head(args.examples)["image"]:
        cv2.imwrite(str(out / f"worst_{Path(name).stem}.jpg"), vis_cache[name])
    best = df[df["gt"] > 0].sort_values(["errors", "correct"], ascending=[True, False])
    for name in best.head(args.examples)["image"]:
        cv2.imwrite(str(out / f"best_{Path(name).stem}.jpg"), vis_cache[name])

    # grid of misclassified crops
    if crops:
        tiles = []
        for crop, txt in crops[:30]:
            t = cv2.resize(crop, (160, 160))
            t = cv2.copyMakeBorder(t, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(t, txt[:24], (3, 177), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(out / "misclassified_crops.jpg"), grid)

    tot = df[["gt", "correct", "misclassified", "false_alarm", "missed"]].sum()
    print(tot.to_string())
    print("\nTop confusions:", confusions.most_common(8))
    print("saved to", out)


if __name__ == "__main__":
    main()
