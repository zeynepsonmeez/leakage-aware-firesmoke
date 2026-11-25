"""Create the three train/val/test splits compared in this study.

split_official  D-Fire's own test folder; validation drawn at random (stratified) from its train folder
split_random    image-level stratified random 70/15/15 split (ignores groups)
split_grouped   group-aware 70/15/15 split: every near-duplicate group stays in one subset;
                groups larger than --large-group are fixed to train

The script also measures leakage for each split: for every test image, the pHash distance to its
nearest training image.

Inputs:  metadata/groups.csv, metadata/phash.csv
Outputs: metadata/manifest.csv, outputs/tables/split_leakage.csv, outputs/tables/split_composition.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from common import CLASS_NAMES, META_DIR, ROOT
from group_images import hamming

THRESHOLDS = [0, 4, 8, 10, 12]


def official_split(df, val_frac, seed):
    split = df["official_split"].copy()
    train_idx = df.index[split == "train"]
    _, val_idx = train_test_split(train_idx, test_size=val_frac, stratify=df.loc[train_idx, "label"],
                                  random_state=seed)
    split.loc[val_idx] = "val"
    return split


def random_split(df, frac, seed):
    rest, test = train_test_split(df.index, test_size=frac, stratify=df["label"], random_state=seed)
    train, val = train_test_split(rest, test_size=frac / (1 - frac), stratify=df.loc[rest, "label"],
                                  random_state=seed)
    split = pd.Series("train", index=df.index)
    split.loc[val], split.loc[test] = "val", "test"
    return split


def take_group_fold(df, idx, frac_of_total, total, seed):
    """Pick one StratifiedGroupKFold fold from `idx` whose size is close to frac_of_total * total."""
    n_splits = max(2, round(len(idx) / (frac_of_total * total)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    sub = df.loc[idx]
    _, fold = next(sgkf.split(sub, sub["label"], sub["group_id"]))
    return sub.index[fold]


def grouped_split(df, frac, large_group, seed):
    split = pd.Series("train", index=df.index)
    free = df.index[df["group_size"] <= large_group]
    test = take_group_fold(df, free, frac, len(df), seed)
    split.loc[test] = "test"
    val = take_group_fold(df, free.difference(test), frac, len(df), seed)
    split.loc[val] = "val"
    return split


def leakage(df, column, hashes, dark):
    train = (df[column] == "train").to_numpy()
    test = (df[column] == "test").to_numpy()
    tr, te = hashes[train], hashes[test]
    nearest = np.concatenate([hamming(te[i:i + 256], tr).min(1) for i in range(0, len(te), 256)])
    rows = []
    for subset, mask in [("all", np.ones(len(te), bool)), ("non-dark", ~dark[test]), ("dark", dark[test])]:
        row = {"split": column, "test_subset": subset, "n_test": int(mask.sum())}
        for t in THRESHOLDS:
            row[f"le_{t}"] = round(float((nearest[mask] <= t).mean()), 4) if mask.any() else np.nan
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--frac", type=float, default=0.15, help="val and test fraction")
    parser.add_argument("--large-group", type=int, default=500, help="groups larger than this go to train")
    parser.add_argument("--dark-threshold", type=float, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = Path(args.meta)

    df = (pd.read_csv(meta / "groups.csv")
          .merge(pd.read_csv(meta / "phash.csv"), on="file")
          .merge(pd.read_csv(meta / "clean.csv")[["file", "label_box_side"]], on="file"))
    df["source"] = df["file"].str.extract(r"/(AoF|WEB|PublicDataset)", expand=False)

    n_off_train = (df["official_split"] == "train").sum()
    df["split_official"] = official_split(df, args.frac * len(df) / n_off_train, args.seed)
    df["split_random"] = random_split(df, args.frac, args.seed)
    df["split_grouped"] = grouped_split(df, args.frac, args.large_group, args.seed)

    cols = ["file", "label", "source", "label_box_side", "group_id", "group_size",
            "split_official", "split_random", "split_grouped"]
    df[cols].to_csv(meta / "manifest.csv", index=False)

    # Sanity check: no group may appear in more than one subset of the grouped split
    assert (df.groupby("group_id")["split_grouped"].nunique() == 1).all(), "group crosses subsets"

    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    comp = []
    for column in ["split_official", "split_random", "split_grouped"]:
        for subset, part in df.groupby(column):
            row = {"split": column, "subset": subset, "n": len(part), "share": round(len(part) / len(df), 4)}
            row.update({CLASS_NAMES[k]: round(v, 4) for k, v in part["label"].value_counts(normalize=True).items()})
            row.update({k: round(v, 4) for k, v in part["source"].value_counts(normalize=True).items()})
            comp.append(row)
    comp = pd.DataFrame(comp)
    comp.to_csv(tables / "split_composition.csv", index=False)

    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)
    dark = (df["gray_mean"] < args.dark_threshold).to_numpy()
    leak = pd.DataFrame([r for c in ["split_official", "split_random", "split_grouped"] for r in leakage(df, c, hashes, dark)])
    leak.to_csv(tables / "split_leakage.csv", index=False)

    pd.set_option("display.width", 160)
    print("Split composition (class and source shares per subset):")
    print(comp.to_string(index=False))
    print("\nLeakage: share of test images whose nearest train image is within Hamming distance t")
    print(leak.to_string(index=False))


if __name__ == "__main__":
    main()
