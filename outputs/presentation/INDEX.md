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
