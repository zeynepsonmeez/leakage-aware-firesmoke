# Presentation figures

Images in this folder contain dataset images and are kept out of git (some WEB images carry TV
logos). Use them in the class presentation only; for the paper use `outputs/figures/` (AoF examples
and charts only). Figures in `outputs/figures/` are listed here too, so this is the full list.
All numbers are from the group-aware v2 split with 3 seeds unless marked v1.

| File | What it shows | Message for the slide |
|---|---|---|
| `presentation/01_near_duplicate_pairs_by_distance.png` | Official test image next to its nearest train image, rows by pHash distance 0-16 | Up to distance ~10-12 the pairs are the same scene; the official test set is full of near-copies of training images |
| `presentation/02_dark_images_chain_groups_BEFORE_fix.png` | Samples from the largest groups of the first pHash-only grouping | Dark night frames link unrelated cameras into one giant group; one reason the grouping was rebuilt with CNN embeddings and calibrated on 150 hand-labeled pairs (agreement 47% -> 81%) |
| `presentation/03_examples_with_boxes_small_objects.png` | AoF examples with fire (orange) and smoke (green) boxes | Labels that look wrong are often correct but tiny; 12% of fire images have a largest flame under 8 px at 224 x 224 |
| `figures/fig_examples.png` | Example images per class (AoF only) | What the three classes look like |
| `figures/fig_class_by_source.png` | Class composition per source | Sources differ: AoF mostly normal, WEB fire-heavy, PublicDataset smoke-heavy. 47.5% of AoF images have a near-duplicate in another source, so no source hold-out |
| `figures/fig_leakage_curve.png` | Share of test images with a train near-duplicate, per split | **Main result:** official and random splits leak ~55% at pHash distance 10 (67% under the lenient rule); v2 has 0% under the lenient rule |
| `figures/fig_group_sizes.png` | Images per group-size bin | Most images are singletons; a few fixed AoF cameras hold thousands of images and are fixed to training |
| `figures/fig_brightness.png` | Brightness distribution per class | 35% of fire images are dark (night): risk of a "dark means fire" shortcut, tested in `fig_shortcut_test` |
| `figures/fig_hsv_profiles.png` | Mean H, S, V histograms per class | Fire separates by hue; smoke and normal look almost the same in color |
| `figures/fig_baseline_hsv_rf_confusion.png` | Baseline test confusion matrices per split | Smoke is the weakest class for the color baseline and is confused with both normal and fire |
| `figures/fig_results_main.png` | Test macro F1 (seed mean, 95% group-bootstrap CI), 4 models x splits | Every model drops on the group-aware split: Large 0.963 -> 0.890, HSV 0.877 -> 0.680. On v2 Small > HSV (+0.19), Large > Small (+0.019), 384 > 224 (+0.022), all significant |
| `figures/fig_leaked_vs_clean.png` | Random-split models scored on leaked vs clean test images | Same model, same test set: leaked images are much easier (HSV 0.947 vs 0.731, Large 0.972 vs 0.920); the gap stays on WEB images only |
| `figures/fig_recall_by_size.png` | Fire and smoke recall by largest-box size, v2 test | Tiny fires (< 8 px): fire recall HSV 0.30, Small 0.43, Large 0.50, 384 0.65, but 88-98% still raise an alarm (mostly as smoke) |
| `figures/fig_false_alarms.png` | Alarm rate on normal images at exactly 90% validation fire/smoke recall, exclusive categories | All normals: HSV 43%, Small 4.7%, Large 2.3%, 384 1.4%. Fog/haze is the main CNN false-alarm source (Small 13%, Large 5.6%, wide CI) |
| `figures/fig_training_curves.png` | Validation macro F1 per epoch | Group-aware validation plateaus lower than the leaky splits |
| `figures/fig_confusion_hsv_rf.png` | Baseline confusion matrices (seed 42) | Smoke and normal are confused on the group-aware split |
| `figures/fig_confusion_mnv3_small.png` | MobileNetV3-Small confusion matrices (seed 42) | |
| `figures/fig_confusion_mnv3_large.png` | MobileNetV3-Large confusion matrices (seed 42) | |
| `figures/fig_confusion_mnv3_large_384.png` | MobileNetV3-Large at 384 x 384 (seed 42) | Higher input resolution helps small flames: macro F1 0.912 vs 0.890, significant; tiny-fire recall 0.50 -> 0.65 |
| `presentation/predictions_examples.png` | 3x3 v2 test prediction screen (MobileNetV3-Large, seed 42); fixed-seed random sample (`seed 42`), one image per group, from live `predict.py` outputs: row 1 correct, row 2 wrong, row 3 hard scenes (fog-only, night fire, sunset-only) | Example correct, wrong, and hard-scene predictions with class probabilities (local only, contains WEB images) |
| `figures/fig_predictions.png` | 3x2 v2 test prediction screen, AoF cameras only (MobileNetV3-Large, seed 42); fixed-seed random sample (`seed 42`), one image per group, from live `predict.py` outputs (row 2 shows normal and smoke errors; AoF has 0 fire errors in v2 test) | Report-safe example predictions from surveillance cameras with class probabilities |
| `presentation/failure_cases_v2.png` | Five distinct MobileNetV3-Large (v2 test, seed 42) failure cases with YOLO boxes; fixed-seed random draw (`seed 42`), one image per group: fog false alarm, small fire (< 8 px), fire/smoke confusion, night error, confirmed label error | Detailed failure analysis across five distinct error types (local only; contains WEB images; details in `outputs/tables/failure_cases_v2.csv`) |
| `presentation/failure_cases_v2_gradcam.png` | Side-by-side 224 x 224 input and Grad-CAM heat map (predicted class) for the same five v2 failure cases | Shows directly why each error occurs: blurred droplets, dominant smoke hiding a 5.6 px flame, fire-truck light glow, unannotated night flame, and mislabeled black smoke (local only) |
| `figures/fig_shortcut_test.png` | Intervention test: mask flames vs mask elsewhere; darken normal images | **No dark-means-fire shortcut:** darkening normals lowers fire calls (2.1% -> 0.5%); by day masking the flames leaves 43% called fire vs 99% for the control |
| `presentation/shortcut_night_masked_examples.png` | Night fire images after masking the labeled boxes | Why 84% of night images stay "fire": flames without a box (incomplete labels) and glow outside the boxes; masking all flames drops p(fire) to ~0 |
| `figures/fig_gradcam_box_energy.png` | Share of Grad-CAM inside label boxes vs box area (v1, seed 42) | The model looks at the flames and smoke: attention inside boxes is 2.5-6x their area |
| `presentation/gradcam_examples.png` | Grad-CAM on correct, false-alarm, missed and mislabeled examples (v1) | Correct: heat on flames/smoke. Fog false alarm: heat on the cloud bank. Missed smoke column: attention spread to sea and sky |
| `presentation/errors_mnv3_large_*.png` | Confident errors, false alarms, missed fires, fire/smoke confusions (v1) | Error types of the Large model |
| `presentation/label_check_changes.png` | The draft verdicts the author changed in the confident-error label check (v1) | 17% of confident model errors are label errors; the author changed 19 of 126 AI drafts |
| `outputs/tables/label_noise.csv` (table, no figure) | Blind random sample of 200 images checked by the author | Dataset-wide label noise is low: 2.5% (normal 0%, smoke 4.6%, fire 4.7%); label errors concentrate where models fail |
