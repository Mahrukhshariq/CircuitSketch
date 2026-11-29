"""Prepare YOUR OWN photographed circuit diagrams as an independent test set.

Two steps:

STEP 1 (before annotating) - normalise the raw phone photos:
    python src/prepare_own_testset.py photos --raw data/own_raw --out data/own_test/images
  * applies the phone's EXIF rotation permanently (otherwise the annotation tool
    and YOLO may see the image rotated differently -> wrong boxes)
  * resizes so the longest side is 1280 px (same as the training data)
  * renames to own_001.jpg, own_002.jpg, ... (no names / personal info in file names)
  * appends a row per image to data/own_test/collection_log.csv (fill in who drew it,
    pen/pencil, paper, lighting, phone) - this is the provenance record the course asks for.

  Then annotate data/own_test/images with LabelImg / CVAT / Roboflow (private project)
  using EXACTLY the class list in datasets/digitize_hcd/classes.txt, and export YOLO txt.

STEP 2 (after annotating) - build the YOLO test dataset with the right class ids:
    python src/prepare_own_testset.py labels --images data/own_test/images \
        --labels data/own_test/labels --label-classes data/own_test/labels/classes.txt \
        --master-classes datasets/digitize_hcd/classes.txt --out datasets/own_test
  * --label-classes is the classes.txt / obj.names your annotation tool exported
    (its order may differ from the training order, so we remap by NAME).
  * writes datasets/own_test/data.yaml that evaluate.py can use.
"""
import argparse
import csv
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from utils import IMG_EXTS, list_images


def cmd_photos(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Path(args.log)
    existing = sorted(out.glob("own_*.jpg"))
    idx = len(existing) + 1
    new_rows = []
    for p in list_images(args.raw):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((args.max_size, args.max_size), Image.LANCZOS)
        name = f"own_{idx:03d}.jpg"
        im.save(out / name, quality=92)  # saved WITHOUT exif -> orientation is fixed
        new_rows.append([name, p.name, "", "", "", "", "", ""])
        idx += 1
    write_header = not log.exists()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", newline="") as f:
        wr = csv.writer(f)
        if write_header:
            wr.writerow(["file", "raw_file", "drawn_by(initials)", "photographed_by",
                         "annotated_by", "pen_or_pencil", "paper_and_lighting", "phone_model"])
        wr.writerows(new_rows)
    print(f"normalised {len(new_rows)} photos into {out}; log -> {log}")


def cmd_labels(args):
    master = [l.strip() for l in Path(args.master_classes).read_text().splitlines() if l.strip()]
    tool = [l.strip() for l in Path(args.label_classes).read_text().splitlines() if l.strip()]
    norm = lambda s: s.lower().replace(" ", "").replace("_", "-")
    master_idx = {norm(n): i for i, n in enumerate(master)}
    remap = {}
    for i, n in enumerate(tool):
        if norm(n) not in master_idx:
            raise SystemExit(f"Class '{n}' from your annotation tool is not in the master list: {master}")
        remap[i] = master_idx[norm(n)]

    out = Path(args.out)
    (out / "images" / "test").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "test").mkdir(parents=True, exist_ok=True)
    n_img = n_box = n_unlabelled = 0
    for p in list_images(args.images):
        lbl = Path(args.labels) / f"{p.stem}.txt"
        lines = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                v = line.split()
                if len(v) >= 5:
                    lines.append(" ".join([str(remap[int(v[0])])] + v[1:5]))
        else:
            n_unlabelled += 1
        shutil.copy(p, out / "images" / "test" / p.name)
        (out / "labels" / "test" / f"{p.stem}.txt").write_text("\n".join(lines))
        n_img += 1
        n_box += len(lines)
    data = {"path": str(out.resolve()), "train": "images/test", "val": "images/test",
            "test": "images/test", "names": {i: n for i, n in enumerate(master)}}
    yaml.safe_dump(data, open(out / "data.yaml", "w"), sort_keys=False)
    print(f"{n_img} images, {n_box} boxes -> {out}/data.yaml")
    if n_unlabelled:
        print(f"WARNING: {n_unlabelled} images had no label file (treated as having no symbols)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("photos")
    a.add_argument("--raw", required=True)
    a.add_argument("--out", default="data/own_test/images")
    a.add_argument("--log", default="data/own_test/collection_log.csv")
    a.add_argument("--max-size", type=int, default=1280)
    b = sub.add_parser("labels")
    b.add_argument("--images", default="data/own_test/images")
    b.add_argument("--labels", default="data/own_test/labels")
    b.add_argument("--label-classes", required=True)
    b.add_argument("--master-classes", default="datasets/digitize_hcd/classes.txt")
    b.add_argument("--out", default="datasets/own_test")
    args = ap.parse_args()
    cmd_photos(args) if args.cmd == "photos" else cmd_labels(args)


if __name__ == "__main__":
    main()
