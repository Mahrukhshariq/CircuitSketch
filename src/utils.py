"""Shared helpers used by several scripts (label I/O, IoU, drawing).

Everything here is plain NumPy / OpenCV so it is easy to explain:
- YOLO label format: one line per object -> "class_id x_center y_center width height"
  with all coordinates normalised to [0, 1] by the image width/height.
"""
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# The 17 classes from the proposal, in the order used for YOLO class ids.
# prepare_dataset.py writes the real order from the COCO file into data.yaml;
# this list is only a fallback / reference (e.g. for LabelImg classes.txt).
DEFAULT_CLASSES = [
    "BJT-NPN", "BJT-PNP", "Capacitor", "Diode", "GND", "I-AC", "I-DC",
    "Inductor", "MOSFET-N", "MOSFET-P", "Op-Amp", "Resistor", "V-AC",
    "V-DC", "V-DC (one port)", "Wire Crossover", "Zener Diode",
]


def list_images(folder):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def load_class_names(data_yaml):
    with open(data_yaml) as f:
        d = yaml.safe_load(f)
    names = d["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return names


def label_path_for(img_path):
    """images/xxx/foo.jpg -> labels/xxx/foo.txt (Ultralytics convention)."""
    p = Path(img_path)
    parts = list(p.parts)
    # replace the LAST 'images' directory with 'labels'
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(txt_path, img_w, img_h):
    """Return (classes[N], boxes_xyxy[N,4]) in pixels."""
    cls, boxes = [], []
    txt_path = Path(txt_path)
    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c, xc, yc, w, h = int(v[0]), *map(float, v[1:5])
            cls.append(c)
            boxes.append([(xc - w / 2) * img_w, (yc - h / 2) * img_h,
                          (xc + w / 2) * img_w, (yc + h / 2) * img_h])
    return np.array(cls, dtype=int), np.array(boxes, dtype=float).reshape(-1, 4)


def box_iou(a, b):
    """IoU matrix between boxes a[N,4] and b[M,4] (xyxy)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def greedy_match(gt_boxes, pred_boxes, pred_conf, iou_thr=0.5):
    """Match predictions to ground truth, highest confidence first.
    Returns list of (pred_idx, gt_idx or -1, iou)."""
    iou = box_iou(pred_boxes, gt_boxes)
    used = set()
    out = []
    for pi in np.argsort(-pred_conf):
        best, best_iou = -1, iou_thr
        for gi in range(len(gt_boxes)):
            if gi not in used and iou[pi, gi] >= best_iou:
                best, best_iou = gi, iou[pi, gi]
        if best >= 0:
            used.add(best)
        out.append((int(pi), best, float(best_iou) if best >= 0 else 0.0))
    return out


def draw_boxes(img, boxes, labels, color, thickness=2):
    for (x1, y1, x2, y2), text in zip(boxes.astype(int), labels):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if text:
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), color, -1)
            cv2.putText(img, text, (x1 + 1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img
