# Leakage-Aware Fire/Smoke Classification on D-Fire

[![tests](https://github.com/zeynepsonmeez/leakage-aware-firesmoke/actions/workflows/tests.yml/badge.svg)](https://github.com/zeynepsonmeez/leakage-aware-firesmoke/actions/workflows/tests.yml)

Fire/smoke/normal image classification on the D-Fire dataset with a leakage-free, group-aware split,
a classical baseline (HSV color histogram + Random Forest) and lightweight CNNs (MobileNetV3-Small and
-Large), plus an analysis of false alarms on clouds, fog and sunsets.

**Key findings**

1. **The official D-Fire split leaks.** 55% of the official test images have a near-duplicate
   (pHash distance <= 10) in the training set, mostly consecutive frames of the same surveillance
   cameras. Exact-duplicate checks (MD5) find none of them.
2. **Leakage inflates every model.** On a group-aware split that keeps near-duplicates together
   (pHash and CNN embeddings, calibrated on 150 hand-labeled pairs), MobileNetV3-Large drops from
   0.963 to 0.890 and the color baseline from 0.877 to 0.680 (mean of 3 seeds). On the random split the
   same Large model scores 0.972 on leaked and 0.920 on clean test images.
3. **CNNs beat color features, mainly on smoke and on false alarms.** On the group-aware split,
   MobileNetV3-Small is 0.19 macro F1 above the baseline, Large adds 0.019 and a 384 x 384 input another
   0.022 (all three differences significant). At 90% fire/smoke recall the baseline raises an alarm on
   43% of normal images, MobileNetV3-Large on 2.3%; fog and haze remain the main false-alarm source.
4. **D-Fire labels are mostly right, but noisy where models fail.** In a blind random sample of 200
   images, 2.5% of the labels are wrong (class-weighted); among the most confident model errors, 17%.
5. **No "dark means fire" shortcut.** Darkening normal images lowers the share called fire (2.1% to
   0.5%), and masking the labeled flames removes most fire calls by day (43% left, 99% when an equal
   area elsewhere is masked).

![Near-duplicate leakage from train into test](outputs/figures/fig_leakage_curve.png)

## Contents

1. [Problem](#1-problem)
2. [Dataset](#2-dataset) ([full inventory](DATA.md))
3. [Method](#3-method)
4. [Results](#4-results)
   - [4.1 Leakage](#41-leakage)
   - [4.2 Main results](#42-main-results)
   - [4.3 Leakage versus test-set composition](#43-leakage-versus-test-set-composition)
   - [4.4 Small objects](#44-small-objects)
   - [4.5 False alarms on hard negatives](#45-false-alarms-on-hard-negatives)
   - [4.6 Errors and label noise](#46-errors-and-label-noise)
   - [4.7 Where the model looks](#47-where-the-model-looks)
   - [4.8 Intervention test for a "dark means fire" shortcut](#48-intervention-test-for-a-dark-means-fire-shortcut)
   - [4.9 Five failure cases](#49-five-failure-cases)
5. [Limitations](#5-limitations) ([Use of AI tools](#use-of-ai-tools))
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
21,527 images with YOLO bounding boxes for fire and smoke, released under CC0 1.0. For the full data
inventory — download details, split counts, cleaning audit, near-duplicate group statistics, and
ethics/sharing notes — see [DATA.md](DATA.md).

| Source (file prefix) | Images | Normal | Smoke | Fire |
|---|---|---|---|---|
| `WEB` (internet) | 11,807 | 39% | 25% | 36% |
| `AoF` (the authors' surveillance cameras) | 8,384 | 60% | 24% | 16% |
| `PublicDataset` (HPWREN, FESB, FireNet) | 1,336 | 12% | 67% | 20% |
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

Every image gets a 64-bit perceptual hash (pHash) and a ResNet50 (ImageNet) embedding. Two images are
linked when their pHashes differ in at most 10 bits and their embeddings have cosine similarity >= 0.5,
or when the cosine similarity alone is >= 0.90 (`GROUP_RULE` in `src/group_images.py`). Linked images
are merged into connected components, so a group can be a whole video or a fixed camera.

The rule was chosen on 150 image pairs drawn across pHash and cosine ranges and labeled by hand as
"same scene" or not (`metadata/review/calibration_verdicts.csv`). The first version of this project
used pHash alone (distance <= 10, <= 2 for dark images); it agreed with the hand labels on 47% of the
pairs, the current rule on 81% (`grouping_rules.csv`). Looser rules agreed more often but chained
unrelated scenes into one group of up to 16,081 images. The result is 7,767 groups: 6,823 single images
and three large groups (6,185, 1,336 and 717 images), mostly fixed AoF cameras.

47.5% of the AoF images have a near-duplicate in another source, mostly in `WEB`
(`source_overlap.csv`); the sources are therefore not independent, and no source hold-out is reported.

### 3.2 Splits

| Split | Construction | Train / val / test |
|---|---|---|
| Official | D-Fire's own `test/` folder; validation drawn at random from `train/` | 65 / 15 / 20 % |
| Random | image-level, stratified by class | 70 / 15 / 15 % |
| Group-aware v1 | the same on the pHash-only groups of the first version | 70.7 / 14.6 / 14.6 % |
| **Group-aware (v2)** | `StratifiedGroupKFold` on the near-duplicate groups; groups larger than 500 images fixed to train; then purging | 79.4 / 10.8 / 9.9 % |

All split steps use seed 42. In the group-aware split no group crosses subsets. Purging then moves every
validation or test group with a near-duplicate in training under a more lenient rule (pHash <= 16 with
cosine >= 0.7, or cosine >= 0.90) into training, repeated until none is left. Because the large AoF
groups go to training, its test set has mostly internet images (90%) and more fire images (33% vs 26%
in training) than the other splits; section 4.3 separates this effect from leakage.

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
F1 (patience 5). Every model is trained with seeds 42, 43 and 44 with deterministic GPU settings;
results are seed means. On the v1 split the CNNs were trained with seed 42 only.

### 3.4 Evaluation

- **Metric:** macro F1 on the test set (argmax decision), plus per-class precision, recall and F1.
- **Confidence intervals:** 95% bootstrap over near-duplicate groups (images of one group are resampled
  together) of the seed-mean score, and paired bootstrap for differences between models on the same
  test images.
- **Leaked vs clean:** test images of the random and official splits are divided by whether they have a
  training near-duplicate under the lenient purging rule; the same model is scored on both parts, for
  all test images and for `WEB` images only.
- **Object size:** fire and smoke recall by the short side of the largest box at 224 x 224 (< 8 px,
  8-16 px, > 16 px).
- **Hard negatives:** the 748 normal test images of the v2 split were marked by hand, without model
  predictions, as clouds (250), fog or haze (77), sunsets (100) or none of these; 364 show at least one.
  115 of them were already marked by the author in the first version; for the other 633, draft marks
  came from an AI assistant, and the author reviewed all 633 and accepted them unchanged.
  False alarms are counted at the threshold on `1 - p(normal)` where exactly 90% of validation fire/smoke
  images raise an alarm, in mutually exclusive categories (one kind only, or two or more kinds).
- **Label check** (v1 split): the 126 test images that MobileNetV3-Large misclassifies with probability
  >= 0.95 were labeled "label error", "model error" or "unsure". Draft verdicts came from an AI assistant;
  the author reviewed all 126 and changed 19.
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
| Group-aware v1 | 0.0% | 0.2% | 0.5% | 1.7% |
| Group-aware v2 | 0.0% | 0.0% | 0.4% | 1.9% |

Under the lenient purging rule, 67% of the non-dark official test images and none of the v2 test images
have a training near-duplicate; v1 still had 34%, one reason it was replaced. For surveillance (`AoF`) images of the
official test set the pHash share is 96% at distance <= 8.

### 4.2 Main results

Macro F1, mean of 3 seeds (± standard deviation over seeds) with 95% group-bootstrap confidence
intervals on the v2 split (`results_main.csv`). v1 CNN results are from seed 42 only.

| Model | Official | Random | Group-aware v1 | Group-aware v2 |
|---|---|---|---|---|
| HSV + Random Forest | 0.877 | 0.880 | 0.792 | 0.680 ± 0.004 [0.638, 0.717] |
| MobileNetV3-Small | 0.952 | 0.947 | 0.883 | 0.871 ± 0.008 [0.847, 0.893] |
| MobileNetV3-Large | 0.963 | 0.955 | 0.900 | 0.890 ± 0.011 [0.864, 0.910] |
| MobileNetV3-Large, 384 x 384 | | | 0.921 | 0.912 ± 0.014 [0.893, 0.928] |

![Main results](outputs/figures/fig_results_main.png)

Paired differences on the v2 test set (`results_paired.csv`):

| Comparison | Difference in macro F1 | 95% CI | Significant |
|---|---|---|---|
| MobileNetV3-Small vs HSV + RF | +0.191 | [+0.163, +0.223] | yes |
| MobileNetV3-Large vs -Small | +0.019 | [+0.008, +0.031] | yes |
| Large 384 vs Large 224 | +0.022 | [+0.011, +0.034] | yes |

Recall per class on the v2 split: the baseline recognizes fire (0.81) better than smoke (0.62) or
normal (0.62); MobileNetV3-Large reaches 0.87-0.90 on all three classes.

Precision / recall / F1 per class on the v2 test set, mean of 3 seeds (`results_per_class.csv`, which
also has the standard deviations and the other splits):

| Model | Normal | Smoke | Fire | Macro |
|---|---|---|---|---|
| HSV + Random Forest | 0.707 / 0.621 / 0.661 | 0.622 / 0.615 / 0.618 | 0.714 / 0.814 / 0.760 | 0.681 / 0.683 / 0.680 |
| MobileNetV3-Small | 0.913 / 0.896 / 0.904 | 0.801 / 0.859 / 0.828 | 0.906 / 0.857 / 0.881 | 0.873 / 0.871 / 0.871 |
| MobileNetV3-Large | 0.942 / 0.901 / 0.921 | 0.818 / 0.897 / 0.855 | 0.916 / 0.871 / 0.893 | 0.892 / 0.890 / 0.890 |
| MobileNetV3-Large, 384 x 384 | 0.958 / 0.937 / 0.947 | 0.863 / 0.896 / 0.878 | 0.917 / 0.902 / 0.909 | 0.913 / 0.912 / 0.912 |

Smoke has the lowest precision for every model: smoke is the class that absorbs errors from both
sides (fog and haze called smoke, distant fires called smoke). The confusion matrices of seed 42, with
the v2 split as the "Group-aware split" panel, are in `outputs/figures/fig_confusion_*.png`.

Macro PR-AUC (one-vs-rest average precision, mean of 3 seeds ± SD) on the v2 test set
(`results_pr_auc.csv`, which also holds all splits and per-class values): HSV + RF `0.745 ± 0.005`,
MobileNetV3-Small `0.935 ± 0.003`, MobileNetV3-Large `0.953 ± 0.003`, Large 384 `0.961 ± 0.004`.
As with F1, smoke is the lowest-AP class for every model (`0.625` to `0.933`).

### 4.3 Leakage versus test-set composition

The group-aware test set differs from the others in composition, so its lower scores could partly come
from harder images. Scoring one model on the leaked and clean parts of the same test set isolates the
leakage effect (`results_leaked_clean.csv`, random split):

| Model | Leaked | Clean | Leaked, `WEB` only | Clean, `WEB` only | Group-aware v2 |
|---|---|---|---|---|---|
| HSV + Random Forest | 0.947 | 0.731 | 0.927 | 0.738 | 0.680 |
| MobileNetV3-Small | 0.970 | 0.899 | 0.959 | 0.898 | 0.871 |
| MobileNetV3-Large | 0.972 | 0.920 | 0.965 | 0.920 | 0.890 |

The gap stays when only internet images are compared, so it is not a camera-versus-internet effect.
Most of the drop is leakage; the remaining 3-5 points come from the harder v2 test set.

![Leaked vs clean](outputs/figures/fig_leaked_vs_clean.png)

### 4.4 Small objects

On the v2 split, fire recall for flames shorter than 8 px at 224 x 224 is 0.30 for the baseline, 0.43
for Small and 0.50 for Large (0.65 at 384 x 384), against 0.93-0.96 for flames over 16 px. Yet 88-98%
of these small-fire images still raise an alarm, mostly as smoke: in distant fires the visible smoke
column dominates the image (`results_by_size.csv`).

### 4.5 False alarms on hard negatives

Alarm rate on normal images of the v2 test set at 90% validation fire/smoke recall, seed means
(`results_false_alarms.csv`):

| Normal images | HSV + RF | MobileNetV3-Small | MobileNetV3-Large | Large 384 |
|---|---|---|---|---|
| All normals (748) | 42.9% | 4.7% | 2.3% | 1.4% |
| Clouds only (193) | 28.3% | 3.6% | 1.4% | 1.2% |
| Fog / haze only (66) | 53.0% | 13.1% | 5.6% | 3.0% |
| Sunsets only (42) | 58.7% | 0.8% | 0.0% | 1.6% |
| Two or more kinds (63) | 74.6% | 6.9% | 1.6% | 1.6% |
| None of these (384) | 41.6% | 3.9% | 2.5% | 1.2% |

The color baseline mistakes orange skies for flames and grey clouds for smoke. The CNNs handle clouds
and sunsets, but fog and haze remain their main false-alarm source. The fog category is small, so its
intervals are wide (Large: 1.7-18.2%).

![False alarms](outputs/figures/fig_false_alarms.png)

Two operating points are reported: the table above sets a threshold on `1 - p(normal)` for 90%
validation recall on fire+smoke combined (`results_false_alarms.csv`), whereas the table below sets
a threshold on `p(fire)` for 90% validation recall on fire images alone
(`results_false_alarms_fire90.csv`):

| Normal images (at 90% val fire recall) | HSV + RF | MobileNetV3-Small | MobileNetV3-Large | Large 384 |
|---|---|---|---|---|
| All normals (748) | 24.3% | 4.2% | 3.2% | 1.6% |
| Clouds only (193) | 11.7% | 2.3% | 0.9% | 0.0% |
| Fog / haze only (66) | 45.5% | 10.6% | 15.7% | 7.6% |
| Sunsets only (42) | 53.2% | 2.4% | 2.4% | 2.4% |
| Two or more kinds (63) | 66.1% | 9.0% | 3.2% | 1.1% |
| None of these (384) | 16.9% | 3.6% | 2.3% | 1.4% |
| Test fire recall (697) | 87.0% | 89.4% | 89.1% | 90.1% |

### 4.6 Errors and label noise

**Dataset-wide label noise.** 200 images drawn at random from the whole dataset (70 normal, 65 smoke,
65 fire), shown without any model prediction, were checked by the author (`label_noise.py`,
`outputs/tables/label_noise.csv`):

| Label | Reviewed | Wrong | Rate | 95% CI (Wilson) |
|---|---|---|---|---|
| Normal | 70 | 0 | 0.0% | [0.0, 5.2] |
| Smoke | 65 | 3 | 4.6% | [1.6, 12.7] |
| Fire | 64 (+1 unsure) | 3 | 4.7% | [1.6, 12.9] |
| Dataset, class-weighted | | | 2.5% | |

Wrong smoke labels were scenes without smoke or with a visible flame; wrong fire labels were smoke only
or no fire. An AI assistant labeled the same sample blindly beforehand, only to measure agreement; it
agreed with the author on 96% of the 168 images both decided (Cohen's kappa 0.24, low because almost
all labels are correct). The author's verdicts are the ones reported.

**Confident errors.** This analysis was done on the v1 split (seed 42). MobileNetV3-Large makes 300 errors on 3,150 group-aware test images: 118 false alarms, 49 missed fires
and 133 confusions between fire and smoke. Of the 126 confident errors, 97 are model errors, 21 (17%)
label errors and 8 unclear (`metadata/label_check.csv`). All false alarms are genuine model errors
(fog, low clouds, a fogged lens); the label errors are almost all fire/smoke confusions. Label errors
are thus about seven times more common among confident model errors than in the dataset as a whole.

### 4.7 Where the model looks

Median share of Grad-CAM attention inside the label boxes, against the share of the image the boxes
cover (v1 split, seed 42, `gradcam_box_energy_summary.csv`):

| | Box area | Attention inside boxes | Ratio |
|---|---|---|---|
| Fire, day (662) | 4.8% | 18% | 3.7x |
| Fire, night (397) | 0.8% | 5% | 5.7x |
| Smoke, day (727) | 20% | 60% | 2.5x |

Attention is concentrated on the flames and smoke, and even more so at night, so there is no sign of a
"dark means fire" shortcut. False alarms on fog put the attention on the cloud bank.

![Grad-CAM attention inside boxes](outputs/figures/fig_gradcam_box_energy.png)

### 4.8 Intervention test for a "dark means fire" shortcut

Grad-CAM only shows where the model looks, so the images were also changed and re-scored
(`shortcut_test.py`, MobileNetV3-Large, v2 split, 3 seeds, fire test images each seed calls fire):

| Change | Day fire images (435) | Night fire images (61) |
|---|---|---|
| Mask an equal area away from the flames (control) | 99% still fire | 99% still fire |
| Mask the labeled flames (inpainting) | 64% | 92% |
| Mask the flames, boxes +50%, dark fill | 43% [41, 49] | 84% [76, 91] |

| Change | Day normal images (715) called fire |
|---|---|
| As is | 2.1% |
| Darkened to the typical night brightness | 0.5% |

Darkness alone does not make the model say fire; it lowers the fire calls. By day, removing the labeled
flames removes most fire calls. At night most images stay fire after masking; inspection showed that
these images contain flames without a box (incomplete labels) and glow that the masks do not cover.
When all visible flames are masked by hand the fire probability falls to about zero, so the night result
points to incomplete boxes rather than a shortcut, but this was checked on examples only.

![Shortcut test](outputs/figures/fig_shortcut_test.png)

### 4.9 Five failure cases

One error of MobileNetV3-Large on the v2 test set (seed 42) was drawn at random (`seed 42`, at most
one image per near-duplicate group) from each of five distinct error types (`src/failure_cases.py`,
`outputs/tables/failure_cases_v2.csv`). The annotated figure with YOLO boxes and the matching
Grad-CAM overlays are kept locally at `outputs/presentation/failure_cases_v2.png` and
`outputs/presentation/failure_cases_v2_gradcam.png` because they include `WEB` images (the `AoF` +
`PublicDataset` subset has no night errors in the v2 test set).

1. **Fog mistaken for smoke (`AoF00000.jpg`, normal -> smoke, `p_smoke = 1.000`).** This normal AoF
   frame shows a hillside seen through hazy air, with blurred water droplets/smudges on the
   lens/window at left and upper right. With no bounding boxes in the ground truth, the diffuse
   grey-white patches visually resemble faint smoke plumes, causing a confident false alarm. Grad-CAM
   places peak attention directly on the blurred droplet patch at the left and secondary attention on
   the upper-right smudge.
2. **Small fire (`WEB08754.jpg`, fire -> smoke, `p_smoke = 0.981`, `p_fire = 0.017`).** A large smoke
   plume covers roughly a quarter of the image, while the only labeled flame box shrinks to 5.6 px on
   its short side once resized to 224 x 224. Because the flame virtually disappears at classification
   resolution, the model predicts smoke — still raising an alarm, but missing the fire label.
   Grad-CAM focuses entirely on the large smoke plume inside the green box and ignores the tiny
   flame box at its lower-right edge.
3. **Fire/smoke confusion (`WEB08010.jpg`, smoke -> fire, `p_fire = 1.000`).** The labeled smoke haze
   occupies the upper portion of the frame, while two fire trucks in the lower foreground cast bright
   orange-red light across their reflective markings and the dry grass. No open flame is visible, yet
   the intense orange-red illumination makes the model predict fire with certainty. Grad-CAM
   concentrates on the glowing fire-truck lights in the lower foreground rather than on the smoke
   plume above.
4. **Night error (`WEB07867.jpg`, smoke -> fire, `p_fire = 0.915`).** In this dark night frame (mean
   gray 37.0), only a smoke box is annotated over the rising plume, so the image receives the label
   smoke. However, a bright orange fire glow is clearly visible at the base of the plume inside the
   bottom of the box without a fire annotation; the model responds to that glow and predicts fire.
   Grad-CAM peaks sharply on that unannotated orange glow at the base of the plume rather than on
   the dark background.
5. **Suspected label error (`WEB06057.jpg`, fire -> smoke, `p_smoke = 1.000`).** Two large bounding
   boxes drawn over thick black smoke rising from a high-rise building are mistakenly tagged as YOLO
   class 1 (`fire`) instead of class 0 (`smoke`), with no visible flames inside either box. The
   model's confident smoke prediction is correct; this error was confirmed as a label error in
   `metadata/label_check.csv`. Grad-CAM sits directly on the dense black smoke column in the left
   mislabeled box, with secondary attention on the smoke column at right.

## 5. Limitations

- pHash is unreliable for very dark images; leakage among night images may be underestimated.
- The group-aware test set has a different composition from the training set (section 3.2).
- Three seeds show the training variance (up to 0.014 macro F1) but not the variance of the split itself.
- Hard negatives were marked by one reviewer, with AI drafts for most of the v2 images.
- D-Fire labels were not corrected: about 2.5% of all labels and one in six confident model errors are
  wrong, and some flames have no box, which weakens the night masking test.
- Full confident-error analysis (`error_analysis.py`) and Grad-CAM were done on the v1 split with one seed; the five failure cases in section 4.9 are from the v2 split (seed 42).
- Grad-CAM maps are 7 x 7 at 224 x 224 and coarse for small flames.
- Each hand review (calibration pairs, hard negatives, label noise) was done by one person.
- Without the JPEG quality-95 re-encoding used for the training cache, predictions change on 1.6% of v2 test images (max probability difference 0.60), showing the model is not fully invariant to compression differences.

### Use of AI tools

An AI coding assistant helped write the code and the text. All reviews of images were decided by the
author: the calibration pairs and the label-noise sample were labeled by the author without AI
suggestions. For hard negatives (633 v2 images) and the confident-error check (126 images), the AI
prepared draft labels; the author reviewed every image, changing 0 and 19 of them. The AI's blind
label-noise verdicts were used only to report agreement.

## 6. Relation to prior work

Ruangsang and Pramkeaw (2026) measured the same leakage in D-Fire for object detection: with pHash at
Hamming distance <= 5, 46.0% of the official test images have a near-duplicate in training (this
project: 45.6% across all official test images, 43.5% on non-dark images at distance <= 4), and YOLOv8 mAP@0.5 is about 2.9 points lower on clean test images.
They divided the official test set into clean and duplicate images without re-splitting or retraining.
This project studies image classification, re-splits by near-duplicate groups and retrains every model,
separates leakage from test-set composition, reports leakage across thresholds, calibrates the
grouping against hand-labeled pairs, and adds hard-negative false alarms, label-noise estimates and a
shortcut test by intervention.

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
| Grouping and splits | `python embed_images.py` | `data/processed/embeddings_resnet50.npz` |
| | `python calibrate_pairs.py --import ../metadata/review/calibration_marks_2026-12-14.csv` then `python grouping_rules.py` | `metadata/review/calibration_verdicts.csv`, `outputs/tables/grouping_rules.csv` |
| | `python group_images.py` | `metadata/phash.csv`, `metadata/groups.csv` |
| | `python make_splits.py` | `metadata/manifest.csv` (all four splits) |
| Exploration | `python eda.py` | `outputs/figures/fig_*.png`, `outputs/tables/eda_*.csv` |
| Baseline | `python baseline_hsv_rf.py` | `outputs/preds/hsv_rf/` |
| CNNs | `python cache_images.py --short-side 256` | resized images in `data/processed/` |
| | `python train_mnv3.py --arch small --split split_grouped --seed 42` | `outputs/preds/mnv3_small/seed42/` (repeat for `large`, each split and seeds 43, 44) |
| | `python cache_images.py --short-side 432` then `python train_mnv3.py --arch large --split split_grouped --size 384 --cache 432` | `outputs/preds/mnv3_large_384/` |
| Hard negatives | `python hard_negative_review.py --import ../metadata/review/hard_negative_marks_2026-12-04.csv ../metadata/review/hard_negative_marks_round2_2026-12-07.csv ../metadata/review/hard_negatives_v2_author_2026-12-16.csv --label-error-means-none` | `metadata/hard_negatives.csv` (add `--split split_grouped_v1 --out hard_negatives_v1.csv` for v1) |
| Evaluation | `python evaluate.py` | `outputs/tables/results_*.csv`, figures |
| Error analysis | `python error_analysis.py` | `outputs/tables/errors_*.csv` |
| | `python label_check.py --import ../metadata/review/label_check_final_2026-12-07.csv` | `metadata/label_check.csv` |
| | `python gradcam.py` | `outputs/tables/gradcam_*.csv`, figure |
| | `python label_noise.py --import ../metadata/review/label_noise_author_2026-12-21.csv` | `metadata/label_noise.csv`, `outputs/tables/label_noise.csv` |
| | `python shortcut_test.py` | `outputs/tables/shortcut_test.csv`, figure |
| | `python failure_cases.py` | `outputs/tables/failure_cases_v2.csv`, local figure |

All hand reviews are stored as exported CSVs in `metadata/review/`, so the commands above reproduce
the results without repeating them. To redo a review, `hard_negative_review.py` (with `--round2` for the
second round) and `label_check.py --draft` build local review pages in `data/processed/`.

**Inference.** Run `predict.py` from `src/` on a single image or a folder (default checkpoint:
`outputs/models/mnv3_large_split_grouped_seed42.pt`). Preprocessing matches training: short-side resize
via `cache_images.resize_short_side`, in-memory JPEG quality-95 re-encoding matching `cache_images.py`
(disable with `--no-jpeg`), uncropped square resize, and ImageNet normalization (`MEAN`, `STD` in
`train_mnv3.py`).

```bash
cd src
python predict.py ../data/raw/test/images/AoF06723.jpg
python predict.py path/to/folder --save-dir ../data/processed/pred_vis
```

Model checkpoints (`*.pt`) are not tracked in git; retrain them with `train_mnv3.py` (which writes
checkpoints to `outputs/models/`). Without weights or raw images, all result tables and charts can
still be reproduced from the tracked probabilities under `outputs/preds/` (`cd src && python evaluate.py`).

**Tests.** `pytest` (packages in `requirements-ci.txt`) checks the tracked metadata, predictions and
tables without needing the images: class counts, that no group crosses subsets in the group-aware
split, that every prediction file covers its subset, that the result tables match the predictions and
that the README quotes them. GitHub Actions runs the tests on every push.

CNN training uses deterministic GPU settings and a fixed seed; the other steps are deterministic as well. The
trained models' predictions are in `outputs/preds/`; the weights are kept locally in `outputs/models/`.

## 8. Repository layout

```
DATA.md                dataset inventory, provenance, splits, cleaning audit and ethics
src/                   pipeline scripts (common.py, metrics.py, predict.py, failure_cases.py, ...)
tests/                 pytest consistency checks (no GPU, weights or images needed)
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
