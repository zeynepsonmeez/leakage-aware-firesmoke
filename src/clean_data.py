"""Remove corrupt images, exact duplicates and images with unusable labels.

Checks, in order:
  1. label file missing or malformed  -> removed (the image-level label cannot be trusted)
  2. image cannot be decoded           -> removed
  3. exact duplicates (same MD5)       -> one copy kept; if the copies carry different labels,
                                          all copies are removed as a label conflict

Near-duplicates are NOT removed here: they are grouped later so that each group stays in a single
split.

Inputs:  metadata/labels.csv
Outputs: metadata/clean.csv (kept images, with width/height/md5)
         metadata/cleaning_log.csv (one row per removed image and the reason)
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import META_DIR, RAW_DIR, imread


def inspect(path):
    data = path.read_bytes()
    img = imread(path)
    if img is None:
        return {"md5": hashlib.md5(data).hexdigest(), "readable": False, "width": None, "height": None}
    h, w = img.shape[:2]
    return {"md5": hashlib.md5(data).hexdigest(), "readable": True, "width": w, "height": h}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw, meta = Path(args.raw), Path(args.meta)

    labels = pd.read_csv(meta / "labels.csv")
    paths = [raw / f for f in labels["file"]]
    with ThreadPoolExecutor(args.workers) as pool:
        info = list(tqdm(pool.map(inspect, paths), total=len(paths), desc="Reading images"))
    df = pd.concat([labels, pd.DataFrame(info)], axis=1)

    log = []

    def drop(mask, reason, detail=""):
        for f in df.loc[mask, "file"]:
            log.append({"file": f, "reason": reason, "detail": detail})
        return df.loc[~mask]

    df = drop(df["label_status"] == "missing", "missing_label")
    df = drop(df["label_status"] == "malformed", "malformed_label")
    df = drop(~df["readable"].astype(bool), "corrupt_image")

    # Exact duplicates
    dup_groups = df[df.duplicated("md5", keep=False)].groupby("md5")
    to_remove = {}
    for md5, group in dup_groups:
        files = sorted(group["file"])
        if group["label"].nunique() > 1:
            for f in files:
                to_remove[f] = ("label_conflict", f"md5={md5}; labels={sorted(group['label'].unique().tolist())}")
        else:
            for f in files[1:]:
                to_remove[f] = ("exact_duplicate", f"kept {files[0]}")
    for f, (reason, detail) in to_remove.items():
        log.append({"file": f, "reason": reason, "detail": detail})
    df = df[~df["file"].isin(to_remove)]

    keep_cols = ["file", "label", "label_name", "n_fire_boxes", "n_smoke_boxes", "dfire_category",
                 "fire_box_side", "smoke_box_side", "label_box_side", "third_party", "width", "height", "md5"]
    df[keep_cols].to_csv(meta / "clean.csv", index=False)
    log_df = pd.DataFrame(log, columns=["file", "reason", "detail"])
    log_df.to_csv(meta / "cleaning_log.csv", index=False)

    print(f"Input images:   {len(labels)}")
    print(f"Removed images: {len(log_df)}")
    if len(log_df):
        print(log_df["reason"].value_counts().to_string())
    print(f"Kept images:    {len(df)}")
    print(df["label_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
