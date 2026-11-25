"""Group near-duplicate images with perceptual hashing.

1. Compute a 64-bit pHash for every image (cached in metadata/phash.csv).
2. Find all image pairs whose Hamming distance is <= --keep-pairs (metadata/near_pairs.csv).
3. Merge pairs with distance <= --threshold into connected components with union-find.
   Each component is one group: images that must stay together in a single split.

Inputs:  metadata/clean.csv
Outputs: metadata/phash.csv, metadata/near_pairs.csv, metadata/groups.csv
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from common import META_DIR, RAW_DIR

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a, b):
    """Pairwise Hamming distances between uint64 hash vectors a (n,) and b (m,) -> (n, m)."""
    x = a[:, None] ^ b[None, :]
    return POPCOUNT[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1, dtype=np.uint8)


def compute_hashes(files, raw, workers):
    def ph(f):
        with Image.open(raw / f) as img:
            return str(imagehash.phash(img))
    with ThreadPoolExecutor(workers) as pool:
        return list(tqdm(pool.map(ph, files), total=len(files), desc="pHash"))


def near_pairs(hashes, max_dist, chunk=512):
    n = len(hashes)
    rows = []
    for start in tqdm(range(0, n, chunk), desc="Pairs"):
        block = hashes[start:start + chunk]
        d = hamming(block, hashes[start:])            # compare only with later images (j > i)
        i, j = np.nonzero(d <= max_dist)
        keep = j > i                                   # drop self pairs on the diagonal
        i, j = i[keep], j[keep]
        rows.append(np.stack([i + start, j + start, d[i, j]], axis=1))
    return np.concatenate(rows) if rows else np.empty((0, 3), dtype=np.int64)


def union_find_groups(n, pairs):
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--threshold", type=int, default=10, help="max Hamming distance merged into one group")
    parser.add_argument("--keep-pairs", type=int, default=16, help="max distance saved to near_pairs.csv")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw, meta = Path(args.raw), Path(args.meta)

    df = pd.read_csv(meta / "clean.csv")
    cache = meta / "phash.csv"
    if cache.exists() and set(pd.read_csv(cache)["file"]) == set(df["file"]):
        df = df.merge(pd.read_csv(cache), on="file")
        print(f"Loaded cached hashes from {cache}")
    else:
        df["phash"] = compute_hashes(df["file"].tolist(), raw, args.workers)
        df[["file", "phash"]].to_csv(cache, index=False)
    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)

    pairs = near_pairs(hashes, args.keep_pairs)
    pd.DataFrame({
        "file_a": df["file"].values[pairs[:, 0]],
        "file_b": df["file"].values[pairs[:, 1]],
        "distance": pairs[:, 2],
    }).to_csv(meta / "near_pairs.csv", index=False)
    print(f"Pairs with distance <= {args.keep_pairs}: {len(pairs)}")

    merge = pairs[pairs[:, 2] <= args.threshold, :2]
    df["group_id"] = union_find_groups(len(df), merge)
    df["group_size"] = df.groupby("group_id")["file"].transform("size")
    df["official_split"] = df["file"].str.split("/").str[0]
    df[["file", "label", "group_id", "group_size", "official_split"]].to_csv(meta / "groups.csv", index=False)

    groups = df.groupby("group_id")
    sizes = groups.size()
    print(f"\nThreshold {args.threshold}: {len(df)} images -> {len(sizes)} groups")
    print(f"  singletons: {(sizes == 1).sum()} | groups of 2-10: {((sizes > 1) & (sizes <= 10)).sum()} | "
          f"11-100: {((sizes > 10) & (sizes <= 100)).sum()} | >100: {(sizes > 100).sum()}")
    print(f"  largest groups: {sizes.sort_values(ascending=False).head(10).tolist()}")
    multi = groups["official_split"].nunique() > 1
    in_split_groups = df["group_id"].isin(multi[multi].index)
    print(f"  groups spanning official train and test: {multi.sum()} "
          f"({in_split_groups.sum()} images, {in_split_groups.mean():.1%})")
    mixed = groups["label"].nunique() > 1
    print(f"  groups with more than one label: {mixed.sum()} "
          f"({df['group_id'].isin(mixed[mixed].index).sum()} images)")


if __name__ == "__main__":
    main()
