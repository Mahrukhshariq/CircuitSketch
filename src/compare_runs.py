"""Compare training runs (hyper-parameter experiments) by their best validation scores.

Usage:  python src/compare_runs.py --runs runs/detect --out results/experiments.csv
Reads runs/detect/*/results.csv (written by Ultralytics during training) and args.yaml.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/detect")
    ap.add_argument("--out", default="results/experiments.csv")
    a = ap.parse_args()
    rows = []
    for r in sorted(Path(a.runs).glob("*/results.csv")):
        df = pd.read_csv(r)
        df.columns = [c.strip() for c in df.columns]
        best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
        args = yaml.safe_load(open(r.parent / "args.yaml"))
        rows.append({"run": r.parent.name, "model": Path(str(args["model"])).name,
                     "imgsz": args["imgsz"], "epochs_run": len(df), "best_epoch": int(best["epoch"]),
                     "val_precision": round(best["metrics/precision(B)"], 4),
                     "val_recall": round(best["metrics/recall(B)"], 4),
                     "val_mAP50": round(best["metrics/mAP50(B)"], 4),
                     "val_mAP50_95": round(best["metrics/mAP50-95(B)"], 4)})
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
