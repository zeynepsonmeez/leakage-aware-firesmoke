# Data Inventory — D-Fire

This document records the provenance, licensing, class schema, splits, cleaning audit, near-duplicate
grouping, and ethics/sharing notes for the dataset used in this project. All counts are taken directly
from `metadata/` and `outputs/tables/*.csv`.

## 1. Source, Citation & License

- **Dataset:** D-Fire — https://github.com/gaia-solutions-on-demand/DFireDataset
- **Citation:** de Venâncio, P. V. A. B., Lisboa, A. C., & Barbosa, A. V. (2022). An automatic fire
  detection system based on deep convolutional neural networks for low-power, resource-constrained
  devices. *Neural Computing and Applications*, 34(18), 15349–15368.
  https://doi.org/10.1007/s00521-022-07467-z
- **License:** CC0 1.0 Universal (D-Fire repository). Files with the `PublicDataset` prefix (drawn
  from HPWREN, FESB, and FireNet) remain under their original third-party licenses.
- **Download record:** "Only images and labels" archive (`D-Fire.zip`, `3,036,222,313` bytes),
  downloaded on **25 November 2026**, extracted under `data/raw/` preserving its `train/` and `test/`
  directories.

## 2. Class Definitions & Labeling Rule

Original YOLO bounding-box annotations use two classes (`0 = smoke`, `1 = fire`). Image and box counts
match the totals published in the D-Fire README (`src/common.py`):

- Box counts: `fire` = **14,692**, `smoke` = **11,865**
- D-Fire image categories: `fire_only` = **1,164**, `smoke_only` = **5,867**,
  `fire_and_smoke` = **4,658**, `none` = **9,838**

For 3-class image classification (`src/convert_labels.py`):

| Class ID | Name | Rule | Images | Share |
|---|---|---|---|---|
| `0` | `normal` | No bounding boxes | 9,838 | 45.7% |
| `1` | `smoke` | At least one smoke box, no fire box | 5,867 | 27.3% |
| `2` | `fire` | At least one fire box (`fire_only` + `fire_and_smoke`) | 5,822 | 27.0% |
| | **Total** | | **21,527** | **100.0%** |

## 3. Counts and Resolution by Source

Sources are identified by filename prefix (`outputs/tables/eda_class_by_source.csv`,
`outputs/tables/eda_resolution.csv`):

| Source | Description | Normal | Smoke | Fire | Total | Median W × H | Min short side | Short side < 224 px |
|---|---|---|---|---|---|---|---|---|
| `WEB` | Internet images | 4,658 (39.5%) | 2,926 (24.8%) | 4,223 (35.8%) | 11,807 | 640 × 379 | 142 px | 3.02% |
| `AoF` | Authors' surveillance cameras | 5,014 (59.8%) | 2,041 (24.3%) | 1,329 (15.9%) | 8,384 | 1280 × 720 | 225 px | 0.00% |
| `PublicDataset` | HPWREN, FESB, FireNet | 166 (12.4%) | 900 (67.4%) | 270 (20.2%) | 1,336 | 540 × 360 | 194 px | 0.22% |
| **Total** | | **9,838** | **5,867** | **5,822** | **21,527** | | | |

## 4. Splits (Train / Validation / Test)

All splits are stored in `metadata/manifest.csv` and use random seed `42` (`outputs/tables/split_composition.csv`):

| Split | Subset | Images | Share | Normal | Smoke | Fire | `WEB` | `AoF` | `PublicDataset` |
|---|---|---|---|---|---|---|---|---|---|
| `split_official` | train | 13,991 | 65.0% | 45.5% | 27.2% | 27.3% | 55.1% | 38.9% | 6.0% |
| `split_official` | val | 3,230 | 15.0% | 45.5% | 27.2% | 27.3% | 53.9% | 39.6% | 6.6% |
| `split_official` | test | 4,306 | 20.0% | 46.6% | 27.5% | 25.9% | 54.9% | 38.6% | 6.5% |
| `split_random` | train | 15,068 | 70.0% | 45.7% | 27.3% | 27.0% | 54.7% | 39.3% | 6.0% |
| `split_random` | val | 3,229 | 15.0% | 45.7% | 27.3% | 27.0% | 54.7% | 38.2% | 7.1% |
| `split_random` | test | 3,230 | 15.0% | 45.7% | 27.2% | 27.1% | 55.8% | 38.1% | 6.2% |
| `split_grouped_v1` | train | 15,227 | 70.7% | 49.2% | 27.8% | 23.0% | 47.2% | 47.3% | 5.6% |
| `split_grouped_v1` | val | 3,150 | 14.6% | 37.2% | 25.9% | 36.9% | 72.9% | 21.3% | 5.8% |
| `split_grouped_v1` | test | 3,150 | 14.6% | 37.2% | 25.9% | 36.9% | 74.0% | 16.4% | 9.6% |
| `split_grouped` (v2) | train | 17,082 | 79.4% | 48.7% | 25.8% | 25.6% | 45.9% | 48.3% | 5.8% |
| `split_grouped` (v2) | val | 2,322 | 10.8% | 33.2% | 34.1% | 32.8% | 89.1% | 2.5% | 8.4% |
| `split_grouped` (v2) | test | 2,123 | 9.9% | 35.2% | 31.9% | 32.8% | 89.5% | 3.5% | 7.0% |

In `split_grouped` (v2), connected-component groups larger than 500 images (mostly fixed `AoF`
surveillance cameras) are assigned to `train`, and purging iteratively moves any validation or test
group linked to `train` under the lenient rule (`pHash <= 16` with ResNet50 cosine `>= 0.7`, or
cosine `>= 0.90`) into `train`. As a result, lenient-rule train-to-test leakage on non-dark test
images drops from **66.6%** (`split_official`) and **34.3%** (`split_grouped_v1`) to **0.0%** in
`split_grouped` (v2) (`outputs/tables/split_leakage.csv`).

## 5. Cleaning Audit, Duplicates & Near-Duplicate Groups

- **Corrupt / unreadable files:** **0** (`metadata/cleaning_log.csv` has no dropped rows).
- **Exact duplicates (MD5):** **0** across all 21,527 images (`metadata/clean.csv`).
- **Out-of-frame bounding boxes:** **8** smoke boxes across 8 images extended slightly past the image
  boundary (`< 0.1` in normalized coordinates) and were clipped instead of discarded
  (`metadata/labels.csv`, `clipped_boxes`).
- **Near-duplicate groups (v2):** Built with `GROUP_RULE` (`pHash <= 10` and ResNet50 cosine `>= 0.5`,
  or cosine `>= 0.90`) in `src/group_images.py`, calibrated on 150 hand-labeled pairs (81% agreement
  vs 47% for pHash-only; `outputs/tables/grouping_rules.csv`). This produces **7,767** groups:
  - **6,823** singleton images
  - **3** groups larger than 500 images (`6,185`, `1,336`, and `717` images; 8,238 images total,
    mostly fixed `AoF` cameras; next largest groups have `339` and `121` images)
- **Cross-source overlap (`outputs/tables/source_overlap.csv`):**

| Source | Images | With near-duplicate in another source | Share | Fire/smoke share among overlaps |
|---|---|---|---|---|
| `AoF` | 8,384 | 3,984 | 47.5% | 46.5% |
| `WEB` | 11,807 | 246 | 2.1% | 28.5% |
| `PublicDataset` | 1,336 | 369 | 27.6% | 98.9% |

  Because nearly half of `AoF` images have a near-duplicate in another source (mostly `WEB`), the
  three sources are not independent; source hold-out evaluation was therefore not used.
- **Label quality audits:** A blind class-stratified random sample of 200 images across the full
  dataset estimated **2.5%** class-weighted label noise (`normal` 0.0%, `smoke` 4.6%, `fire` 4.7%;
  `outputs/tables/label_noise.csv`). On the v1 split, reviewing the 126 confident errors of
  MobileNetV3-Large (`p >= 0.95`) identified 21 (**17%**) label errors (`metadata/label_check.csv`).

## 6. Ethics, Privacy & Redistribution

- **Personal data:** D-Fire is a public, open-access wildfire/outdoor-scene benchmark and is not
  intended to collect personal data.
- **Third-party imagery and logos:** `WEB` images include frames with visible TV/news logos and
  third-party watermarks. For that reason, figures containing `WEB` frames stay local under
  `outputs/presentation/` (gitignored), while tracked figures under `outputs/figures/` use only
  charts and `AoF` surveillance camera examples.
- **Why raw images are not redistributed:** Although the core D-Fire dataset is CC0 1.0, the raw
  archive (`D-Fire.zip`, ~3.04 GB) is excluded from this repository due to its size and because
  `PublicDataset` files retain their separate original licenses. Instead, the repository tracks
  derived metadata (`metadata/`), split assignments (`metadata/manifest.csv`), model predictions
  (`outputs/preds/`), and summary tables (`outputs/tables/`) so every reported metric can be verified
  without redistributing the images.
