"""Evaluate a trained model on several test sets and build comparison tables.

Usage:
    python src/evaluate.py --model models/y11s_1024.pt \
        --sets digitize_test=datasets/digitize_hcd/data.yaml own_photos=datasets/own_test/data.yaml \
        --engineered-dir datasets/engineered --out results/eval

For every set this runs Ultralytics validation on the *test* split and records
precision, recall, mAP@50 and mAP@50-95, overall and per class. Ultralytics also
saves the confusion matrix and PR curves in results/eval/<set>/.

Outputs:
    results/eval/summary.csv          one row per test set  (put this table in the report)
    results/eval/per_class.csv        AP50 per class for every test set
    results/eval/map_comparison.png   bar chart comparing the test sets
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from ultralytics import YOLO

from utils import list_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", nargs="+", default=[], help="name=path/to/data.yaml")
    ap.add_argument("--engineered-dir", nargs="*", default=[], help="folder(s) made by make_engineered_set.py")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.001, help="low conf is standard for mAP")
    ap.add_argument("--out", default="results/eval")
    args = ap.parse_args()

    sets = dict(s.split("=", 1) for s in args.sets)
    for ed in args.engineered_dir:
        for y in sorted(Path(ed).glob("*/data.yaml")):
            sets[f"{Path(ed).name}/{y.parent.name}"] = str(y)
    if not sets:
        raise SystemExit("give --sets and/or --engineered-dir")

    model = YOLO(args.model)
    out = Path(args.out).resolve()
    rows, per_class = [], {}
    for name, yml in sets.items():
        print(f"\n=== {name} ===")
        m = model.val(data=yml, split="test", imgsz=args.imgsz, conf=args.conf, batch=8,
                      project=str(out), name=name.replace("/", "__"), exist_ok=True,
                      plots=True, verbose=False)
        b = m.box
        dy = yaml.safe_load(open(yml))
        n_img = len(list_images(Path(dy["path"]) / dy["test"]))
        rows.append({"test_set": name, "images": n_img,
                     "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                     "mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4)})
        col = {}
        for i, c in enumerate(b.ap_class_index):
            col[m.names[int(c)]] = round(float(b.ap50[i]), 4)
        per_class[name] = col

    summary = pd.DataFrame(rows)
    pc = pd.DataFrame(per_class)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    pc.to_csv(out / "per_class.csv")
    print("\n", summary.to_string(index=False))
    print("\nAP50 per class:\n", pc.to_string())

    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(summary)), 4))
    x = range(len(summary))
    ax.bar([i - 0.2 for i in x], summary["mAP50"], 0.4, label="mAP@50")
    ax.bar([i + 0.2 for i in x], summary["mAP50_95"], 0.4, label="mAP@50-95")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["test_set"], rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Fine-tuned model on each test set")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "map_comparison.png", dpi=150)
    print("saved", out / "summary.csv", out / "per_class.csv", out / "map_comparison.png")


if __name__ == "__main__":
    main()
