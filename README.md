# Leakage-Aware Fire/Smoke Classification

Fire/Smoke Classification with Leakage-Free Splits and False Alarm Analysis on the D-Fire Dataset.

This project compares a classical baseline (HSV color histogram + Random Forest) with lightweight
deep models (MobileNetV3-Small/Large) for three-class image classification (fire / smoke / normal).
Near-duplicate images are grouped with perceptual hashing and kept in a single split, and false
alarms are measured separately on hard negatives (clouds, fog, sunsets).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Data

The [D-Fire dataset](https://github.com/gaia-solutions-on-demand/DFireDataset) (de Venâncio et al., 2022)
is used. Download the "only images and labels" package from the links in its README and extract it
under `data/raw/`, keeping the `train/` and `test/` folders (the official 80/20 split). The dataset
is released under CC0 1.0; images prefixed with `PublicDataset` come from third-party sources
(HPWREN, FESB, FireNet) and remain subject to their original terms. Images are not redistributed in
this repository.

- Downloaded: 25 November 2026
- Archive: `D-Fire.zip`, 3,036,222,313 bytes, 21,527 images and 21,527 YOLO label files
- Sources by file prefix: `WEB` (11,807), `AoF` (8,384), `PublicDataset` (1,336)

## Pipeline

```bash
cd src
python convert_labels.py   # YOLO boxes -> image-level labels (metadata/labels.csv)
python clean_data.py       # corrupt files, missing labels, exact duplicates (metadata/clean.csv)
python group_images.py     # near-duplicate groups from perceptual hashes (metadata/groups.csv)
python make_splits.py      # official, random and group-aware splits (metadata/manifest.csv)
python eda.py              # exploratory figures and tables (outputs/)
python baseline_hsv_rf.py  # HSV histogram + Random Forest, tuned per split on val (outputs/preds/hsv_rf/)
python cache_images.py --short-side 256   # resized image cache for training
python train_mnv3.py --arch small --split split_grouped   # MobileNetV3: run for small/large x 3 splits
python cache_images.py --short-side 432                    # cache for the 384 x 384 run
python train_mnv3.py --arch large --split split_grouped --size 384 --cache 432
python hard_negative_review.py            # review page for hand-picking hard negatives
python hard_negative_review.py --round2 <round1.csv>     # second review page: images marked "none" in round 1
python hard_negative_review.py --import <round1.csv> <round2.csv> --label-error-means-none   # metadata/hard_negatives.csv
python evaluate.py         # all models and splits: tables and figures in outputs/
python error_analysis.py   # error types of MobileNetV3-Large on the group-aware test set
python label_check.py --draft <draft.csv>   # review page for confident disagreements (label or model error?)
python label_check.py --import <final.csv>  # metadata/label_check.csv
python gradcam.py          # Grad-CAM examples and share of attention inside label boxes
```

`metadata/manifest.csv` is the single index used by every model. Each row is one image with its
label, source, the short side of its largest labeled box relative to the image (`label_box_side`),
its near-duplicate group, and its subset (`train` / `val` / `test`) under each of the three splits.

Near-duplicate grouping: images are linked when their 64-bit pHashes differ by at most 10 bits, and
linked images form groups through union-find. Very dark images (mean gray level below 40 on a 64x64
thumbnail) produce almost identical pHashes regardless of the scene and would chain unrelated
cameras together, so they are only linked at a distance of at most 2.

Image-level labels: an image with at least one fire box is `fire` (2), an image with only smoke
boxes is `smoke` (1), and an image without boxes is `normal` (0). YOLO class ids are `0 = smoke`,
`1 = fire`, verified against the box counts in the D-Fire README. Eight smoke boxes that overshoot
the frame by less than 0.1 are clipped to [0, 1] instead of being discarded.

## Splits

| Split | Construction | Train / val / test |
|---|---|---|
| `split_official` | D-Fire `test/` folder; validation drawn at random from `train/` | 65 / 15 / 20 % |
| `split_random` | image-level stratified random split | 70 / 15 / 15 % |
| `split_grouped` | StratifiedGroupKFold on near-duplicate groups; groups larger than 500 images fixed to train | 70.7 / 14.6 / 14.6 % |

All random steps use seed 42.

## Results

All numbers are on the test set; "group-aware" is the leakage-free split. Tables are in `outputs/tables/`,
figures in `outputs/figures/`.

**Leakage.** With pHash distance <= 10, 54.8% of the (non-dark) official test images and 54.6% of the
random-split test images have a near-duplicate in training; on the group-aware split it is 1.7%
(`split_leakage.csv`, `fig_leakage_curve`).

**Main results** (macro F1; 95% CI from a bootstrap over near-duplicate groups; `results_main.csv`,
`fig_results_main`):

| Model | Official | Random | Group-aware |
|---|---|---|---|
| HSV histogram + Random Forest | 0.876 | 0.882 | 0.783 [0.752, 0.811] |
| MobileNetV3-Small | 0.951 | 0.939 | 0.883 [0.842, 0.917] |
| MobileNetV3-Large | 0.963 | 0.955 | 0.900 [0.875, 0.921] |
| MobileNetV3-Large, 384 x 384 | - | - | 0.921 [0.892, 0.943] |

- **Leakage vs test-set composition.** The same random-split model scores much higher on test images
  that have a training near-duplicate than on those that do not: 0.937 vs 0.780 (baseline), 0.955 vs
  0.909 (Small), 0.970 vs 0.931 (Large) (`results_leaked_clean.csv`, `fig_leaked_vs_clean`).
- **Paired differences on the group-aware test set** (`results_paired.csv`): Small - baseline
  +0.100 [0.039, 0.149]; Large - Small +0.017 [-0.027, 0.065]; Large 384 - Large 224 +0.021
  [-0.007, 0.049]. Only the CNN-vs-baseline gap is significant.
- **Object size.** Fire recall is about 0.70-0.72 for flames shorter than 8 px at 224 x 224 (0.78 at
  384 x 384), but 98-99% of these images still raise an alarm, mostly as smoke (`results_by_size.csv`).
- **False alarms** at the threshold where 90% of validation fire/smoke images alarm, on 823 hand-picked
  hard negatives (`results_false_alarms.csv`, `fig_false_alarms`): the baseline alarms on 43% of
  sunsets and 29% of clouds; the CNNs on at most 1-2% of clouds and sunsets, but MobileNetV3-Small
  alarms on 19% of fog/haze images.
- **Label noise.** Of the 126 test images that MobileNetV3-Large gets wrong with probability >= 0.95,
  21 (17%) are label errors, mostly visible flames annotated only as smoke (`metadata/label_check.csv`;
  draft verdicts by an AI assistant, all 126 reviewed by the author, who changed 19).
- **Grad-CAM.** On correctly classified fire images, the share of attention inside the fire boxes is
  3.7x their area by day and 5.7x by night, so there is no sign of a "dark means fire" shortcut
  (`gradcam_box_energy_summary.csv`, `fig_gradcam_box_energy`).

**Reproducibility.** Every step except MobileNetV3 training is deterministic (seed 42) and was re-run
from scratch to identical tables. GPU training is not bit-exact; predictions of the trained models are
in `outputs/preds/` and the weights are kept locally (`outputs/models/`, not tracked).

## Relation to prior work

Ruangsang and Pramkeaw (2026) measured the same leakage in D-Fire for object detection: with a 64-bit
pHash at Hamming distance <= 5, 46.0% of the official test images have a near-duplicate in training
(this project: 46.7% at distance <= 4), and YOLOv8 mAP@0.5 drops by about 2.9 points on the clean
test images. They split the official test set into clean and duplicate images without re-splitting or
retraining. This project addresses image classification and goes further: it re-splits the data by
near-duplicate groups and retrains every model, separates the effect of leakage from the change in
test-set composition (leaked vs clean test images of one model), reports leakage over a range of
thresholds, and adds false alarms on hand-picked hard negatives, a label-noise check and a Grad-CAM test
for a "dark means fire" shortcut.

## Project structure

```
data/raw/              D-Fire images and YOLO labels (not tracked)
data/processed/        resized image caches, HSV features, review pages (not tracked)
metadata/              labels, groups, manifest.csv (splits), hard negatives, label check
metadata/review/       raw exports of the hand reviews (hard negatives, label check)
src/                   pipeline scripts
outputs/preds/         validation and test probabilities of every model
outputs/tables/        result tables
outputs/figures/       figures (PNG and PDF)
outputs/logs/          per-epoch training history
outputs/presentation/  figure index; images with dataset pictures stay local (not tracked)
```

## References

de Venâncio, P. V. A. B., Lisboa, A. C., & Barbosa, A. V. (2022). An automatic fire detection system
based on deep convolutional neural networks for low-power, resource-constrained devices.
*Neural Computing and Applications*, 34(18), 15349–15368. https://doi.org/10.1007/s00521-022-07467-z

Ruangsang, W., & Pramkeaw, P. (2026). Cross-dataset evaluation of YOLOv8 for unmanned aerial vehicle fire
and smoke detection: Benchmark contamination, zero-shot transfer, and onboard deployment on a low-cost
airframe. *Drones*, 10(8), 635. https://doi.org/10.3390/drones10080635
