# Dataset card

## 1. Digitize-HCD (training, validation, test)

| | |
|---|---|
| Source | Mendeley Data, https://data.mendeley.com/datasets/rngcz5wtv8 (DOI 10.17632/rngcz5wtv8) |
| Paper | N. Ahmed, M. F. Adnan, A. Shafiullah, H. J. Parash, M. S. Rahman, I. C. Akib, G. Sarowar, "Digitize-HCD: A dataset for digitization of handwritten circuit diagrams," *Data in Brief*, vol. 59, 111315, 2025. doi:10.1016/j.dib.2025.111315 |
| Licence | CC BY 4.0 — reuse and redistribution allowed with attribution |
| Content | ~1,277 scanned (600 dpi) handwritten circuit diagrams on white A4, drawn by ~176 volunteers with pen or pencil |
| Labels | 17 symbol classes, axis-aligned boxes, COCO JSON (~18,600 instances) |
| Collected / annotated by | The dataset authors (Islamic University of Technology, Bangladesh) |
| Our processing | `src/prepare_dataset.py`: COCO → YOLO, random 70/15/15 split (seed 42), longest side resized to 1280 px. `split_manifest.csv` lists which original file went to which split. |

Class counts per split: `class_counts.csv` (written by the conversion script).

## 2. Own test set (`own_test/`)

Independent test set required by the course guidelines: circuits drawn on paper by us and
volunteers, photographed with phones (not scanned) under different pens, paper and lighting.

| | |
|---|---|
| Size | [FILL: number of images, number of symbols] |
| Collected by | Falah Hilal, Mahrukh Shariq, and volunteer classmates (initials only, see `collection_log.csv`) |
| Annotated by | [FILL] using [LabelImg / CVAT, run locally] |
| Classes | same 17 classes, `classes.txt` |
| Privacy | images contain only circuit drawings: no faces, names, ID cards, screens or documents. Volunteers drew voluntarily and agreed to the images being used in this project and published in the course repository. |
| Licence | CC BY 4.0 (our own work) |

### How to add photos
1. Photograph each drawing from above, filling most of the frame. Vary: pen vs pencil, plain vs lined paper, daylight vs indoor lamp, a few with shadows / slight tilt.
2. Put the raw photos in `data/own_raw/` and run
   `python src/prepare_own_testset.py photos --raw data/own_raw` → normalised `own_###.jpg` files appear in `own_test/images/` and a row per image is added to `own_test/collection_log.csv`. Fill in the empty columns.
3. Annotate `own_test/images/` locally:
   - **LabelImg** (`pip install labelImg`, then `labelImg data/own_test/images data/classes.txt data/own_test/labels`): switch format to **YOLO**, draw a tight box around every symbol, save.
   - or **CVAT** (local Docker / private task): export as "YOLO 1.1" and copy the `.txt` files + `obj.names` (rename to `classes.txt`) into `own_test/labels/`.
   Box rules (same as Digitize-HCD): tight box around the symbol drawing only, not the wire leads beyond the symbol and not the value text (e.g. "10 Ω").
4. `python src/prepare_own_testset.py labels --label-classes data/own_test/labels/classes.txt --master-classes data/classes.txt`

## 3. Engineered test sets
Created by `src/make_engineered_set.py` from the Digitize-HCD test split and our own photos:
motion blur, Gaussian blur, ±15° rotation, perspective warp, random shadows, low light + noise,
strong Gaussian noise, low JPEG quality. Boxes are transformed together with the image.
These are generated on the fly and not stored in the repository (re-create with the script, seed 0).
