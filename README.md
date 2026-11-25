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
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Data

The [D-Fire dataset](https://github.com/gaia-solutions-on-demand/DFireDataset) (de Venâncio et al., 2022)
is used. Download the "only images and labels" package from the links in its README and extract it
under `data/raw/`. The dataset is released under CC0 1.0; images prefixed with `PublicDataset`
come from third-party sources (HPWREN, FESB, FireNet) and remain subject to their original terms.
Images are not redistributed in this repository.

## Project structure

```
data/raw/          D-Fire images and YOLO labels (not tracked)
data/processed/    resized image cache (not tracked)
src/               pipeline scripts
notebooks/         exploratory data analysis
outputs/           predictions, tables and figures
```

## Reference

de Venâncio, P. V. A. B., Lisboa, A. C., & Barbosa, A. V. (2022). An automatic fire detection system
based on deep convolutional neural networks for low-power, resource-constrained devices.
*Neural Computing and Applications*, 34(18), 15349–15368. https://doi.org/10.1007/s00521-022-07467-z
