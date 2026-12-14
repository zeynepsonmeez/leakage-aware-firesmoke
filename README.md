# Leakage-Aware Fire/Smoke Classification on D-Fire

[![tests](https://github.com/zeynepsonmeez/leakage-aware-firesmoke/actions/workflows/tests.yml/badge.svg)](https://github.com/zeynepsonmeez/leakage-aware-firesmoke/actions/workflows/tests.yml)

Fire/smoke/normal image classification on the D-Fire dataset with a leakage-free, group-aware split,
a classical baseline (HSV color histogram + Random Forest) and lightweight CNNs (MobileNetV3-Small and
-Large), plus an analysis of false alarms on clouds, fog and sunsets.

**Key findings**

1. **The official D-Fire split leaks.** 55% of the official test images have a near-duplicate
   (pHash distance <= 10) in the training set, mostly consecutive frames of the same surveillance
   cameras. Exact-duplicate checks (MD5) find none of them.
2. **Leakage inflates every model by 6-9 macro-F1 points.** On a group-aware split that keeps
   near-duplicates together, MobileNetV3-Large drops from 0.963 to 0.900 and the color baseline from
   0.876 to 0.783. The same model scores 0.970 on leaked and 0.931 on clean test images.
3. **CNNs beat color features, mainly on smoke and on false alarms.** On the leakage-free split,
   MobileNetV3 is 10 points better than the baseline. The baseline raises an alarm on 43% of sunsets;
   the CNNs on under 2% of clouds and sunsets, but fog and haze still cause false alarms.
4. **D-Fire labels are noisy.** 17% of the most confident model errors turned out to be label errors,
   mostly visible flames annotated only as smoke.

![Near-duplicate leakage from train into test](outputs/figures/fig_leakage_curve.png)

## Contents

1. [Problem](#1-problem)
2. [Dataset](#2-dataset)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Limitations](#5-limitations)
6. [Relation to prior work](#6-relation-to-prior-work)
7. [Reproducing the results](#7-reproducing-the-results)
8. [Repository layout](#8-repository-layout)
9. [References](#9-references)

## 1. Problem

Camera-based wildfire detection systems must recognize fire and smoke early while raising few false
alarms on scenes that look similar, such as clouds, fog and sunsets. Published results on D-Fire are
high (often above 95% accuracy), but they are measured on random or official splits. D-Fire contains
many frames from the same fixed cameras, so a random split puts almost identical frames in both
training and test sets. This project asks:

- How much of the reported performance comes from this near-duplicate leakage?
- How do a color-based baseline and lightweight CNNs compare once leakage is removed?
- Where do the models still fail: small objects, look-alike scenes, night images, noisy labels?

## 2. Dataset

[D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset) (de Venâncio et al., 2022) has
21,527 images with YOLO bounding boxes for fire and smoke, released under CC0 1.0.

| Source (file prefix) | Images | Normal | Smoke | Fire |
|---|---|---|---|---|
| `WEB` (internet) | 11,807 | 39% | 25% | 36% |
| `AoF` (the authors' surveillance cameras) | 8,384 | 60% | 24% | 16% |
| `PublicDataset` (HPWREN, FESB, FireNet) | 1,336 | 11% | 67% | 22% |
| **Total** | **21,527** | 9,838 | 5,867 | 5,822 |

**Image-level labels.** An image with at least one fire box is `fire`, an image with only smoke boxes is
`smoke`, and an image without boxes is `normal`. YOLO ids (`0 = smoke`, `1 = fire`) were verified
against the box counts in the D-Fire README. Eight smoke boxes that overshoot the frame by less than
0.1 are clipped instead of discarded. No corrupt files and no exact (MD5) duplicates were found.

**Notable properties** (from `src/eda.py`):

- 35% of fire images are night images (mean gray level below 40), against 7% of normal images, which
  creates a risk of a "dark means fire" shortcut.
- Smoke and normal images have almost the same HSV color profile; fire differs by hue.
- In 12% of fire images the largest flame is shorter than 8 px once the image is resized to 224 x 224.

![Example images per class (AoF cameras)](outputs/figures/fig_examples.png)

## 3. Method

### 3.1 Near-duplicate groups

Every image gets a 64-bit perceptual hash (pHash). Two images are linked when their hashes differ in
at most 10 bits; the threshold was chosen by inspecting image pairs at distances 0-16. Linked images
are merged into groups with union-find, so a group can be a whole video or a fixed camera.

Very dark images have nearly identical pHashes whatever the scene, so they chained unrelated cameras
into one group of 2,880 images. Images with mean gray level below 40 are therefore only linked at
distance <= 2. The result is 10,157 groups: 9,266 single images and three large groups (3,739, 1,318
and 718 images) from fixed AoF cameras.

### 3.2 Splits

| Split | Construction | Train / val / test |
|---|---|---|
| Official | D-Fire's own `test/` folder; validation drawn at random from `train/` | 65 / 15 / 20 % |
| Random | image-level, stratified by class | 70 / 15 / 15 % |
| **Group-aware** | `StratifiedGroupKFold` on the near-duplicate groups; groups larger than 500 images fixed to train | 70.7 / 14.6 / 14.6 % |

All random steps use seed 42. In the group-aware split no group crosses subsets. Because the large
AoF groups go to training, its test set has more internet images (74%) and more fire images (37% vs
23% in training) than the other splits; section 4.3 separates this effect from leakage.

### 3.3 Models

| Model | Input | Details |
|---|---|---|
| HSV histogram + Random Forest | 224 x 224 | Joint HSV histogram (16 x 4 x 4 or 32 x 8 x 8 bins) + 300 trees, `class_weight="balanced_subsample"`; bins and `min_samples_leaf` (1 or 5) chosen per split on validation macro F1 (16 x 4 x 4 won everywhere) |
| MobileNetV3-Small / -Large | 224 x 224 | ImageNet-pretrained, last layer replaced by a 3-class head |
| MobileNetV3-Large (ablation) | 384 x 384 | same, group-aware split only |

CNN training: images are squashed to a square without cropping, so that small flames at the frame
edge are kept. Augmentation: random resized crop of 85-100% of the area, horizontal flip, brightness,
contrast and saturation jitter; hue is never changed because color is the main cue for fire.
Class-weighted cross-entropy, AdamW (backbone 3e-4, head 1e-3, weight decay 1e-4), batch 64, one epoch
of warm-up then cosine decay, mixed precision, up to 30 epochs with early stopping on validation macro
F1 (patience 5). Every model is trained once per split.

### 3.4 Evaluation

- **Metric:** macro F1 on the test set (argmax decision), plus per-class recall.
- **Confidence intervals:** 95% bootstrap over near-duplicate groups (images of one group are resampled
  together), and paired bootstrap for differences between models on the same test images.
- **Leaked vs clean:** test images of the random and official splits are divided by whether they have a
  training near-duplicate (distance <= 10); the same model is scored on both parts. Dark images are left
  out because pHash is unreliable for them.
- **Object size:** fire and smoke recall by the short side of the largest box at 224 x 224 (< 8 px,
  8-16 px, > 16 px).
- **Hard negatives:** the 1,172 normal test images of the group-aware split were reviewed by hand, without
  model predictions, in two rounds; 823 show clouds (472), fog or haze (175) or sunsets (301). False
  alarms are counted at the threshold on `1 - p(normal)` where 90% of validation fire/smoke images raise
  an alarm.
- **Label check:** the 126 test images that MobileNetV3-Large misclassifies with probability >= 0.95 were
  labeled "label error", "model error" or "unsure". Draft verdicts came from an AI assistant; the author
  reviewed all 126 and changed 19.
- **Grad-CAM:** for every correctly classified fire/smoke test image, the share of the heat map inside
  the label's boxes is compared with the share of the image the boxes cover.

## 4. Results

All results are on test sets. Tables are in `outputs/tables/`, figures in `outputs/figures/`.

### 4.1 Leakage

Share of non-dark test images with a training near-duplicate (`split_leakage.csv`):

| pHash distance | 0 (identical) | <= 4 | <= 8 | <= 10 |
|---|---|---|---|---|
| Official split | 26.2% | 43.5% | 50.8% | 54.8% |
| Random split | 25.4% | 42.3% | 50.1% | 54.6% |
| Group-aware split | 0.0% | 0.2% | 0.5% | 1.7% |

For surveillance (`AoF`) images of the official test set the share is 96% at distance <= 8.

### 4.2 Main results

Macro F1 with 95% group-bootstrap confidence intervals (`results_main.csv`):

| Model | Official | Random | Group-aware |
|---|---|---|---|
| HSV + Random Forest | 0.876 | 0.882 | 0.783 [0.752, 0.811] |
| MobileNetV3-Small | 0.951 | 0.939 | 0.883 [0.842, 0.917] |
| MobileNetV3-Large | 0.963 | 0.955 | 0.900 [0.875, 0.921] |
| MobileNetV3-Large, 384 x 384 | | | 0.921 [0.892, 0.943] |

![Main results](outputs/figures/fig_results_main.png)

Paired differences on the group-aware test set (`results_paired.csv`):

| Comparison | Difference in macro F1 | 95% CI | Significant |
|---|---|---|---|
| MobileNetV3-Small vs HSV + RF | +0.100 | [+0.039, +0.149] | yes |
| MobileNetV3-Large vs -Small | +0.017 | [-0.027, +0.065] | no |
| Large 384 vs Large 224 | +0.021 | [-0.007, +0.049] | no |

Recall per class on the group-aware split: the baseline recognizes fire well (0.90) but not smoke
(0.70) or normal (0.75); MobileNetV3-Large reaches 0.90-0.91 on all three classes.

### 4.3 Leakage versus test-set composition

The group-aware test set differs from the others in composition, so its lower scores could partly come
from harder images. Scoring one model on the leaked and clean parts of the same test set isolates the
leakage effect (`results_leaked_clean.csv`, random split):

| Model | Leaked test images | Clean test images | Group-aware split |
|---|---|---|---|
| HSV + Random Forest | 0.937 | 0.780 | 0.783 |
| MobileNetV3-Small | 0.955 | 0.909 | 0.883 |
| MobileNetV3-Large | 0.970 | 0.931 | 0.900 |

For the baseline, the clean images and the group-aware split give the same score. For the CNNs most of
the drop is leakage and about 3 points come from the harder group-aware test set.

![Leaked vs clean](outputs/figures/fig_leaked_vs_clean.png)

### 4.4 Small objects

Fire recall falls to 0.70-0.72 for flames shorter than 8 px at 224 x 224 (0.78 at 384 x 384), against
0.96-0.98 for flames over 16 px. Yet 98-99% of these small-fire images still raise an alarm, mostly as
smoke: in distant fires the visible smoke column dominates the image (`results_by_size.csv`).

### 4.5 False alarms on hard negatives

At 90% fire/smoke recall (`results_false_alarms.csv`):

| Hard negatives | HSV + RF | MobileNetV3-Small | MobileNetV3-Large | Large 384 |
|---|---|---|---|---|
| Clouds (472) | 29.4% | 0.2% | 1.3% | 0.2% |
| Fog / haze (175) | 12.6% | 18.9% | 1.7% | 0.6% |
| Sunsets (301) | 43.2% | 0.3% | 0.3% | 0.0% |

The color baseline mistakes orange skies for flames and grey clouds for smoke. The CNNs handle clouds
and sunsets, but fog and haze remain their main false-alarm source: without a threshold, Large calls
23% of fog images smoke.

![False alarms](outputs/figures/fig_false_alarms.png)

### 4.6 Errors and label noise

MobileNetV3-Large makes 300 errors on 3,150 group-aware test images: 118 false alarms, 49 missed fires
and 133 confusions between fire and smoke. Of the 126 confident errors, 97 are model errors, 21 (17%)
label errors and 8 unclear (`metadata/label_check.csv`). All false alarms are genuine model errors
(fog, low clouds, a fogged lens); the label errors are almost all fire/smoke confusions.

### 4.7 Where the model looks

Median share of Grad-CAM attention inside the label boxes, against the share of the image the boxes
cover (`gradcam_box_energy_summary.csv`):

| | Box area | Attention inside boxes | Ratio |
|---|---|---|---|
| Fire, day (662) | 4.8% | 18% | 3.7x |
| Fire, night (397) | 0.8% | 5% | 5.7x |
| Smoke, day (727) | 20% | 60% | 2.5x |

Attention is concentrated on the flames and smoke, and even more so at night, so there is no sign of a
"dark means fire" shortcut. False alarms on fog put the attention on the cloud bank.

![Grad-CAM attention inside boxes](outputs/figures/fig_gradcam_box_energy.png)

## 5. Limitations

- pHash is unreliable for very dark images; leakage among night images may be underestimated.
- The group-aware test set has a different composition from the training set (section 3.2).
- Each CNN was trained once; GPU training is not bit-exact, so retraining gives slightly different numbers.
- Hard negatives were selected by one reviewer; the first round missed many fog images and was
  corrected in a second round.
- D-Fire labels were not corrected; about one in six confident model errors is a label error.
- Grad-CAM maps are 7 x 7 at 224 x 224 and coarse for small flames.

## 6. Relation to prior work

Ruangsang and Pramkeaw (2026) measured the same leakage in D-Fire for object detection: with pHash at
Hamming distance <= 5, 46.0% of the official test images have a near-duplicate in training (this
project: 46.7% at distance <= 4), and YOLOv8 mAP@0.5 is about 2.9 points lower on clean test images.
They divided the official test set into clean and duplicate images without re-splitting or retraining.
This project studies image classification, re-splits by near-duplicate groups and retrains every model,
separates leakage from test-set composition, reports leakage across thresholds, corrects the grouping
for dark images, and adds hard-negative false alarms, a label-noise check and a Grad-CAM shortcut test.

## 7. Reproducing the results

**Setup** (Python 3.13, NVIDIA GPU with CUDA 12.6 for training):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

**Data.** Download the "only images and labels" package from the D-Fire repository and extract it under
`data/raw/`, keeping its `train/` and `test/` folders. The copy used here was downloaded on 25 November
2026 (`D-Fire.zip`, 3,036,222,313 bytes). Images are not redistributed in this repository; files
starting with `PublicDataset` remain under their original licenses.

**Pipeline.** Run the scripts from `src/` in this order:

| Stage | Command | Output |
|---|---|---|
| Labels and cleaning | `python convert_labels.py` | `metadata/labels.csv` |
| | `python clean_data.py` | `metadata/clean.csv` |
| Grouping and splits | `python group_images.py` | `metadata/phash.csv`, `metadata/groups.csv` |
| | `python make_splits.py` | `metadata/manifest.csv` (all three splits) |
| Exploration | `python eda.py` | `outputs/figures/fig_*.png`, `outputs/tables/eda_*.csv` |
| Baseline | `python baseline_hsv_rf.py` | `outputs/preds/hsv_rf/` |
| CNNs | `python cache_images.py --short-side 256` | resized images in `data/processed/` |
| | `python train_mnv3.py --arch small --split split_grouped` | `outputs/preds/mnv3_small/` (repeat for `large` and each split) |
| | `python cache_images.py --short-side 432` then `python train_mnv3.py --arch large --split split_grouped --size 384 --cache 432` | `outputs/preds/mnv3_large_384/` |
| Hard negatives | `python hard_negative_review.py --import ../metadata/review/hard_negative_marks_2026-12-04.csv ../metadata/review/hard_negative_marks_round2_2026-12-07.csv --label-error-means-none` | `metadata/hard_negatives.csv` |
| Evaluation | `python evaluate.py` | `outputs/tables/results_*.csv`, figures |
| Error analysis | `python error_analysis.py` | `outputs/tables/errors_*.csv` |
| | `python label_check.py --import ../metadata/review/label_check_final_2026-12-07.csv` | `metadata/label_check.csv` |
| | `python gradcam.py` | `outputs/tables/gradcam_*.csv`, figure |

The two hand reviews are stored as exported CSVs in `metadata/review/`, so the commands above reproduce
the results without repeating them. To redo a review, `hard_negative_review.py` (with `--round2` for the
second round) and `label_check.py --draft` build local review pages in `data/processed/`.

**Tests.** `pytest` (packages in `requirements-ci.txt`) checks the tracked metadata, predictions and
tables without needing the images: class counts, that no group crosses subsets in the group-aware
split, that every prediction file covers its subset, that the result tables match the predictions and
that the README quotes them. GitHub Actions runs the tests on every push.

Every step except CNN training is deterministic and was re-run from scratch to identical outputs. The
trained models' predictions are in `outputs/preds/`; the weights are kept locally in `outputs/models/`.

## 8. Repository layout

```
src/                   pipeline scripts (common.py and metrics.py are shared helpers)
metadata/              labels, groups, manifest.csv (splits), hard negatives, label check
metadata/review/       raw exports of the hand reviews
outputs/preds/         validation and test probabilities of every model
outputs/tables/        result tables
outputs/figures/       figures (PNG and PDF)
outputs/logs/          per-epoch training history
outputs/presentation/  figure index; figures with dataset images stay local
data/raw/              D-Fire images and labels (not tracked)
data/processed/        image caches, HSV features, review pages (not tracked)
```

## 9. References

de Venâncio, P. V. A. B., Lisboa, A. C., & Barbosa, A. V. (2022). An automatic fire detection system
based on deep convolutional neural networks for low-power, resource-constrained devices.
*Neural Computing and Applications*, 34(18), 15349–15368. https://doi.org/10.1007/s00521-022-07467-z

Ruangsang, W., & Pramkeaw, P. (2026). Cross-dataset evaluation of YOLOv8 for unmanned aerial vehicle fire
and smoke detection: Benchmark contamination, zero-shot transfer, and onboard deployment on a low-cost
airframe. *Drones*, 10(8), 635. https://doi.org/10.3390/drones10080635

## License

Code: MIT (see `LICENSE`). The D-Fire images are not part of this repository; see section 7.
