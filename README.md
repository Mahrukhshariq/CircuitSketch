# CircuitSketch — Handwritten Circuit Diagram Symbol Detection using YOLO

**CS4045 Deep Learning for Perception, Fall 2026 — Option B: Object Detection**

| Name | Student ID | Email | Role |
|---|---|---|---|
| Mahrukh Shariq | 23K-3023 | k233023@nu.edu.pk | Group Coordinator |
| Falah Hilal | 23K-3031 | k233031@nu.edu.pk | Member |

CircuitSketch takes a photo or scan of a hand-drawn circuit diagram and detects its component
symbols (17 classes: resistors, capacitors, diodes, transistors, sources, ground, op-amps …),
drawing a labelled bounding box around each one. We fine-tune a COCO-pretrained Ultralytics
YOLO11 model on the public **Digitize-HCD** dataset and test it on (a) the Digitize-HCD test
split, (b) circuits we drew and photographed ourselves, and (c) "engineered" corrupted copies
(blur, rotation, perspective, shadow, low light, noise, JPEG) to measure robustness.

## Results (fill in after running)

| Model | Test set | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| YOLO11s COCO (no fine-tuning, baseline) | Digitize-HCD test | 0 | 0 | 0 | 0 |
| YOLO11s fine-tuned | Digitize-HCD test | | | | |
| YOLO11s fine-tuned | Own phone photos | | | | |

Full tables: `results/eval/summary.csv`, `results/eval/per_class.csv`, `results/experiments.csv`.

## Repository structure

```
CircuitSketch/
├── notebooks/CircuitSketch_Colab.ipynb   # end-to-end pipeline (run this in Colab)
├── src/
│   ├── prepare_dataset.py      # Digitize-HCD COCO JSON -> YOLO labels, train/val/test split, data.yaml
│   ├── dataset_stats.py        # class distribution, symbol sizes, labelled samples
│   ├── baseline.py             # pretrained COCO YOLO without fine-tuning
│   ├── train.py                # fine-tuning (+ optional rare-class oversampling)
│   ├── compare_runs.py         # table of validation scores of all training runs
│   ├── prepare_own_testset.py  # normalise our phone photos, remap our annotations
│   ├── make_engineered_set.py  # corrupted robustness test sets (boxes move with the image)
│   ├── evaluate.py             # P / R / mAP@50 / mAP@50-95, per class, on every test set
│   ├── error_analysis.py       # correct / misclassified / false alarm / missed + example images
│   └── utils.py                # label I/O, IoU, matching, drawing
├── app/app.py                  # Gradio demo: upload an image, see detections
├── data/
│   ├── README.md               # dataset card: sources, licences, who collected/annotated
│   ├── classes.txt             # the class list (use it in LabelImg / CVAT)
│   ├── own_test/               # our own photos (images/), annotations (labels/), collection_log.csv
│   └── digitize_hcd_yolo/      # converted Digitize-HCD (added after running the notebook)
├── models/                     # fine-tuned weights (best .pt)
├── results/                    # metrics CSVs, plots, confusion matrices, error examples
├── runs/detect/                # Ultralytics training logs and curves
├── docs/                       # proposal, report, presentation, reference papers
└── requirements.txt
```

## How to run

### Option 1 — Google Colab (recommended, needs a GPU)
1. Copy this folder to Google Drive as `MyDrive/CircuitSketch`.
2. Open `notebooks/CircuitSketch_Colab.ipynb` in Colab, set **Runtime → T4 GPU**, and run the cells top to bottom.
   The notebook downloads/converts the dataset, runs the baseline, trains, evaluates, does error analysis and launches the demo.

### Option 2 — local / command line
```bash
pip install -r requirements.txt

# 1. dataset: download & unzip Digitize-HCD from https://data.mendeley.com/datasets/rngcz5wtv8
python src/prepare_dataset.py --src path/to/unzipped --out datasets/digitize_hcd --max-size 1280
python src/dataset_stats.py  --data datasets/digitize_hcd/data.yaml --out results/dataset_stats

# 2. baseline (no fine-tuning)
python src/baseline.py --data datasets/digitize_hcd/data.yaml --model yolo11s.pt --out results/baseline_digitize

# 3. fine-tune
python src/train.py --data datasets/digitize_hcd/data.yaml --model yolo11s.pt --imgsz 1024 --epochs 60 --batch 8 --name y11s_1024
python src/compare_runs.py

# 4. own test set (after photographing + annotating, see data/README.md)
python src/prepare_own_testset.py photos --raw data/own_raw
python src/prepare_own_testset.py labels --label-classes data/own_test/labels/classes.txt --master-classes data/classes.txt
python src/make_engineered_set.py --data datasets/digitize_hcd/data.yaml --out datasets/engineered

# 5. evaluate + error analysis
python src/evaluate.py --model models/y11s_1024.pt \
    --sets digitize_test=datasets/digitize_hcd/data.yaml own_photos=datasets/own_test/data.yaml \
    --engineered-dir datasets/engineered
python src/error_analysis.py --model models/y11s_1024.pt --data datasets/own_test/data.yaml --out results/errors_own

# 6. demo
python app/app.py --model models/y11s_1024.pt
```

If you use the data already in this repo instead of downloading, point `--data` at
`data/digitize_hcd_yolo/data.yaml` after editing its `path:` line to your local folder.

## Method summary
- **Pretrained model:** Ultralytics YOLO11s with COCO weights (transfer learning; the 80-class head is replaced by a 17-class head).
- **Baseline:** the same COCO model with no training → it has no circuit classes, so class-aware mAP = 0; we also report class-agnostic recall.
- **Fine-tuning:** SGD/AdamW (Ultralytics auto), early stopping (patience 15) on validation mAP, mosaic + scale/translate augmentation, horizontal flip, no vertical flip, little colour jitter. Image size 640 vs 1024 compared on the validation split.
- **Evaluation:** precision, recall, mAP@50, mAP@50-95, per-class AP@50, confusion matrix — on the Digitize-HCD test split, our own photos and 8 engineered corruptions.
- **Error analysis:** each prediction is labelled correct / misclassified / false alarm, each missed ground-truth symbol as missed; worst and best images and a grid of misclassified symbols are saved.

## Data and licences
- **Digitize-HCD** — N. Ahmed et al., "Digitize-HCD: A dataset for digitization of handwritten circuit diagrams," *Data in Brief* 59, 111315, 2025. Mendeley Data, DOI 10.17632/rngcz5wtv8. Licence CC BY 4.0. The converted copy in `data/digitize_hcd_yolo/` is resized and re-split by us.
- **Own test set** — drawn and photographed by the group members and volunteers; see `data/README.md` and `data/own_test/collection_log.csv`.
- **Ultralytics YOLO** — AGPL-3.0, https://github.com/ultralytics/ultralytics. COCO-pretrained weights from Ultralytics.

##
