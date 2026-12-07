"""Shared paths and helpers."""
import os
from pathlib import Path

# Fixed timestamp in saved PDFs, so that re-running a script reproduces identical figure files
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
META_DIR = ROOT / "metadata"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Project label scheme
CLASS_NAMES = {0: "normal", 1: "smoke", 2: "fire"}

# Counts published in the D-Fire README, used as sanity checks
DFIRE_IMAGE_COUNTS = {"fire_only": 1164, "smoke_only": 5867, "fire_and_smoke": 4658, "none": 9838}
DFIRE_BOX_COUNTS = {"fire": 14692, "smoke": 11865}


def imread(path):
    """Read an image as BGR. cv2.imread fails on non-ASCII paths on Windows, so decode from bytes."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
