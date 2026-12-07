# Presentation figures

Images in this folder contain dataset images and are kept out of git (some WEB images carry TV
logos). Use them in the class presentation only; for the paper use `outputs/figures/` (AoF examples
and charts only). Figures in `outputs/figures/` are listed here too, so this is the full list.

| File | What it shows | Message for the slide |
|---|---|---|
| `presentation/01_near_duplicate_pairs_by_distance.png` | Official test image next to its nearest train image, rows by pHash distance 0-16 | Up to distance ~10-12 the pairs are the same scene; the official test set is full of near-copies of training images |
| `presentation/02_dark_images_chain_groups_BEFORE_fix.png` | Samples from the largest groups before the dark-image rule | Dark night frames link unrelated cameras into one giant group; motivates linking dark images only at distance <= 2 |
| `presentation/03_examples_with_boxes_small_objects.png` | AoF examples with fire (orange) and smoke (green) boxes | Labels that look wrong are often correct but tiny; 12% of fire images have a largest flame under 8 px at 224 x 224 |
| `figures/fig_examples.png` | Example images per class (AoF only) | What the three classes look like |
| `figures/fig_class_by_source.png` | Class composition per source | Sources differ: AoF mostly normal, WEB fire-heavy, PublicDataset smoke-heavy |
| `figures/fig_leakage_curve.png` | Share of test images with a train near-duplicate, per split | **Main result:** official and random splits leak ~55% at distance 10, group-aware split ~2% |
| `figures/fig_group_sizes.png` | Images per group-size bin | 9,266 singletons; three fixed AoF cameras hold 5,775 images |
| `figures/fig_brightness.png` | Brightness distribution per class | 35% of fire images are dark (night): risk of a "dark means fire" shortcut |
| `figures/fig_hsv_profiles.png` | Mean H, S, V histograms per class | Fire separates by hue; smoke and normal look almost the same in color |
| `figures/fig_baseline_hsv_rf_confusion.png` | Baseline test confusion matrices on the three splits | Macro F1 drops from 0.88 (official/random) to 0.78 (group-aware); smoke is the weakest class and is confused with both normal and fire |
| `figures/fig_results_main.png` | Test macro F1 with 95% bootstrap CI, 3 models x 3 splits | Every model drops on the group-aware split; even with group-level (cluster bootstrap) CIs the intervals do not overlap, so the drop is real |
| `figures/fig_leaked_vs_clean.png` | Random-split models scored on leaked vs clean test images | Same model, same test set: leaked images are much easier (baseline 0.94 vs 0.78) |
| `figures/fig_recall_by_size.png` | Fire and smoke recall by largest-box size, group-aware test | Tiny fires (< 8 px) reach only ~70% fire recall, but 98-99% still raise an alarm (called smoke) |
| `figures/fig_false_alarms.png` | False alarm rate on normal images at 90% fire/smoke recall | Color baseline alarms on 43% of sunsets; CNNs ignore clouds and sunsets but fog/haze still fools them (Small: 19% false alarms on fog) |
| `figures/fig_training_curves.png` | Validation macro F1 per epoch, MobileNetV3-Small and -Large | Group-aware validation plateaus around 0.91-0.92, leaky splits around 0.95-0.97 |
| `figures/fig_confusion_hsv_rf.png` | Baseline confusion matrices (3 splits) | Smoke and normal are confused on the group-aware split |
| `figures/fig_confusion_mnv3_small.png` | MobileNetV3-Small confusion matrices | |
| `figures/fig_confusion_mnv3_large.png` | MobileNetV3-Large confusion matrices | |
| `figures/fig_gradcam_box_energy.png` | Share of Grad-CAM inside label boxes vs box area, fire/smoke x day/night | The model looks at the flames and smoke: attention inside boxes is 2.5-6x their area, and even more concentrated at night, so no "dark means fire" shortcut |
| `presentation/gradcam_examples.png` | Grad-CAM on correct, false-alarm, missed and mislabeled examples | Correct: heat on flames/smoke. Fog false alarm: heat on the cloud bank. Missed smoke column: attention spread to sea and sky |
| `presentation/label_check_changes.png` | The 20 draft verdicts the author changed in the label check | Night glows judged as fire; draft "unsure" cases resolved by the author |
| `figures/fig_confusion_mnv3_large_384.png` | MobileNetV3-Large at 384 x 384, group-aware test | Higher input resolution: macro F1 0.921 vs 0.900 at 224 (paired CI includes 0, so only a trend); tiny-fire recall 72% -> 78%; fog false alarms drop |
