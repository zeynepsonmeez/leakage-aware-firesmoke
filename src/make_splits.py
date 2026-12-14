"""Create the train/val/test splits compared in this study.

split_official     D-Fire's own test folder; validation drawn at random (stratified) from its train folder
split_random       image-level stratified random 70/15/15 split (ignores groups)
split_grouped_v1   version-1 group-aware split (pHash <= 10, dark images <= 2), kept for comparison
split_grouped      group-aware split on the calibrated groups (groups.csv): every group stays in one
                   subset and groups larger than --large-group are fixed to train; then every
                   validation/test image that has a near-duplicate in train under the lenient rule
                   (group_images.PURGE_RULE) is moved to train, repeated until none is left

A source hold-out (train on WEB + PublicDataset, test on AoF) is not built: many WEB images are frames
of the AoF cameras (their "Camera0001" overlays are visible), so after purging, the AoF test set would
be 93% normal images. The overlap is reported instead (outputs/tables/source_overlap.csv).

Leakage is measured for each split: pHash distance from every test image to its nearest training
image, and the share of test images with a training neighbour under the lenient rule.

Inputs:  metadata/groups.csv, metadata/phash.csv, metadata/near_pairs.csv, embeddings (embed_images.py)
Outputs: metadata/manifest.csv, outputs/tables/split_leakage.csv, outputs/tables/split_composition.csv,
         outputs/tables/source_overlap.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from common import CLASS_NAMES, META_DIR, ROOT
from group_images import PURGE_RULE, components, hamming, link_pairs

THRESHOLDS = [0, 4, 8, 10, 12]
SPLITS = ["split_official", "split_random", "split_grouped_v1", "split_grouped"]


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


def take_group_fold(df, idx, frac_of_total, total, seed, group_col="group_id"):
    """Pick one StratifiedGroupKFold fold from `idx` whose size is close to frac_of_total * total."""
    n_splits = max(2, round(len(idx) / (frac_of_total * total)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    sub = df.loc[idx]
    _, fold = next(sgkf.split(sub, sub["label"], sub[group_col]))
    return sub.index[fold]


def grouped_split(df, frac, large_group, seed, group_col="group_id"):
    split = pd.Series("train", index=df.index)
    sizes = df.groupby(group_col)["file"].transform("size")
    free = df.index[sizes <= large_group]
    test = take_group_fold(df, free, frac, len(df), seed, group_col)
    split.loc[test] = "test"
    val = take_group_fold(df, free.difference(test), frac, len(df), seed, group_col)
    split.loc[val] = "val"
    return split


def v1_groups(df):
    """Version-1 groups: pHash distance <= 10, or <= 2 when one image is dark (mean gray < 40)."""
    idx = {f: k for k, f in enumerate(df["file"])}
    near = pd.read_csv(META_DIR / "near_pairs.csv")
    a, b, d = near["file_a"].map(idx).to_numpy(), near["file_b"].map(idx).to_numpy(), near["distance"].to_numpy()
    dark = (df["gray_mean"] < 40).to_numpy()
    keep = d <= np.where(dark[a] | dark[b], 2, 10)
    return components(len(df), a[keep], b[keep])


def purge(split, i, j, moved_to, groups):
    """Move held-out images linked to a training image (pairs i, j) out of val/test until none is left.

    Whole groups move together, so that purging never splits a group across subsets.
    moved_to maps a subset to where its linked images go ("train" or "excluded").
    """
    split = split.to_numpy().copy()
    groups = np.asarray(groups)
    moved = {s: 0 for s in moved_to}
    while True:
        train = split == "train"
        changed = False
        for subset, target in moved_to.items():
            held = split == subset
            bad = np.zeros(len(split), bool)
            bad[j[train[i] & held[j]]] = True
            bad[i[train[j] & held[i]]] = True
            bad = held & np.isin(groups, groups[bad])      # the rest of each affected group goes too
            if bad.any():
                split[bad] = target
                moved[subset] += int(bad.sum())
                changed = True
        if not changed:
            return split, moved


def leakage(df, column, hashes, dark, linked_to_train):
    train = (df[column] == "train").to_numpy()
    test = (df[column] == "test").to_numpy()
    tr, te = hashes[train], hashes[test]
    nearest = np.concatenate([hamming(te[i:i + 256], tr).min(1) for i in range(0, len(te), 256)])
    rows = []
    for subset, mask in [("all", np.ones(len(te), bool)), ("non-dark", ~dark[test]), ("dark", dark[test])]:
        row = {"split": column, "test_subset": subset, "n_test": int(mask.sum())}
        for t in THRESHOLDS:
            row[f"le_{t}"] = round(float((nearest[mask] <= t).mean()), 4) if mask.any() else np.nan
        row["lenient_rule"] = round(float(linked_to_train[test][mask].mean()), 4) if mask.any() else np.nan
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
    li, lj = link_pairs(df["file"].tolist(), **PURGE_RULE)

    n_off_train = (df["official_split"] == "train").sum()
    df["split_official"] = official_split(df, args.frac * len(df) / n_off_train, args.seed)
    df["split_random"] = random_split(df, args.frac, args.seed)
    df["group_id_v1"] = v1_groups(df)
    df["split_grouped_v1"] = grouped_split(df, args.frac, args.large_group, args.seed, "group_id_v1")
    grouped = grouped_split(df, args.frac, args.large_group, args.seed)
    df["split_grouped"], moved_g = purge(grouped, li, lj, {"test": "train", "val": "train"}, df["group_id"])
    print(f"Purged (lenient rule) - grouped: {moved_g} moved to train")

    cols = ["file", "label", "source", "label_box_side", "group_id", "group_size", "group_id_v1"] + SPLITS
    df[cols].to_csv(meta / "manifest.csv", index=False)

    # Sanity checks: no group crosses subsets; nothing held out is linked to train; no AoF in source training
    for col, gcol in (("split_grouped", "group_id"), ("split_grouped_v1", "group_id_v1")):
        assert (df.groupby(gcol)[col].nunique() == 1).all(), f"group crosses subsets in {col}"
    linked = {}
    for col in SPLITS:
        s = df[col].to_numpy()
        flag = np.zeros(len(df), bool)
        flag[lj[s[li] == "train"]] = True
        flag[li[s[lj] == "train"]] = True
        linked[col] = flag & (s != "train")
    assert not linked["split_grouped"][df["split_grouped"].isin(["val", "test"]).to_numpy()].any(),         "held-out image linked to train in split_grouped"

    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    comp = []
    for column in SPLITS:
        for subset, part in df.groupby(column):
            row = {"split": column, "subset": subset, "n": len(part), "share": round(len(part) / len(df), 4)}
            row.update({CLASS_NAMES[k]: round(v, 4) for k, v in part["label"].value_counts(normalize=True).items()})
            row.update({k: round(v, 4) for k, v in part["source"].value_counts(normalize=True).items()})
            comp.append(row)
    comp = pd.DataFrame(comp)
    comp.to_csv(tables / "split_composition.csv", index=False)

    # How many images of each source have a near-duplicate (lenient rule) in another source
    src = df["source"].to_numpy()
    rows = []
    for s in ("AoF", "WEB", "PublicDataset"):
        own = src == s
        other = np.zeros(len(df), bool)
        cross = src[li] != src[lj]
        other[li[cross & own[li]]] = True
        other[lj[cross & own[lj]]] = True
        rows.append({"source": s, "images": int(own.sum()), "with_duplicate_in_other_source": int(other.sum()),
                     "share": round(other.sum() / own.sum(), 4),
                     "fire_or_smoke_share_among_them": round(float((df.loc[other, "label"] > 0).mean()), 4)})
    overlap = pd.DataFrame(rows)
    overlap.to_csv(tables / "source_overlap.csv", index=False)

    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)
    dark = (df["gray_mean"] < args.dark_threshold).to_numpy()
    leak = pd.DataFrame([r for c in SPLITS for r in leakage(df, c, hashes, dark, linked[c])])
    leak.to_csv(tables / "split_leakage.csv", index=False)

    pd.set_option("display.width", 180)
    print("Split composition (class and source shares per subset):")
    print(comp.to_string(index=False))
    print("\nLeakage: share of test images with a training image within pHash distance t, and under the lenient rule")
    print(leak.to_string(index=False))


if __name__ == "__main__":
    main()
