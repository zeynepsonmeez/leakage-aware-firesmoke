"""Resize every image once so that training does not decode full-resolution files each epoch.

Each image is resized so that its short side equals --short-side (aspect ratio kept) and saved as
JPEG (quality 95) under data/processed/short<side>/, mirroring the data/raw/ layout.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from common import META_DIR, PROCESSED_DIR, RAW_DIR, imread

JPEG_QUALITY = 95


def resize_short_side(img, short_side):
    """Resize a BGR image so its short side equals short_side (aspect ratio kept)."""
    h, w = img.shape[:2]
    s = short_side / min(h, w)
    # INTER_AREA for shrinking; a few small WEB images are enlarged with INTER_CUBIC
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-side", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_root = PROCESSED_DIR / f"short{args.short_side}"
    files = pd.read_csv(META_DIR / "manifest.csv")["file"].tolist()

    def resize(f):
        out = out_root / f
        if out.exists():
            return
        img = resize_short_side(imread(RAW_DIR / f), args.short_side)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tofile(str(out))

    with ThreadPoolExecutor(args.workers) as pool:
        list(tqdm(pool.map(resize, files), total=len(files), desc=f"short side {args.short_side}"))
    print(f"Cached {len(files)} images under {out_root}")


if __name__ == "__main__":
    main()
