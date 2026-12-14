"""Group near-duplicate images with perceptual hashes and content embeddings.

1. Compute a 64-bit pHash and the mean/std of a 64x64 grayscale thumbnail for every image
   (cached in metadata/phash.csv) and list all pairs with Hamming distance <= --keep-pairs
   (metadata/near_pairs.csv).
2. Link two images when (pHash distance <= --phash-max and cosine >= --cos-with-phash) or
   cosine >= --cos-alone, where cosine compares ResNet50 embeddings (see embed_images.py).
3. Connected components of the links are the groups: images that must stay in one subset.

The thresholds come from a hand calibration of 150 stratified pairs (calibrate_pairs.py,
grouping_rules.py). pHash alone misses near-duplicates whose framing or exposure changed, and a
lenient rule chains whole cameras into one giant group, so grouping uses this moderate rule while
make_splits.py removes remaining neighbours under PURGE_RULE from validation and test. PURGE_RULE uses
cosine >= 0.7 rather than 0.5: it agrees with 95% of the calibration verdicts (0.5: 96%), and random
pairs of dark images reach cosine ~0.5, so 0.5 would purge most night images from the test set.

Inputs:  metadata/clean.csv, data/processed/embeddings_resnet50.npz
Outputs: metadata/phash.csv, metadata/near_pairs.csv, metadata/groups.csv
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from common import META_DIR, PROCESSED_DIR, RAW_DIR, imread

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Grouping rule (moderate) and the lenient rule used to purge validation/test in make_splits.py
GROUP_RULE = {"phash_max": 10, "cos_with_phash": 0.5, "cos_alone": 0.90}
PURGE_RULE = {"phash_max": 16, "cos_with_phash": 0.7, "cos_alone": 0.90}


def hamming(a, b):
    """Pairwise Hamming distances between uint64 hash vectors a (n,) and b (m,) -> (n, m)."""
    x = a[:, None] ^ b[None, :]
    return POPCOUNT[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1, dtype=np.uint8)


def compute_hashes(files, raw, workers):
    """Return a DataFrame with pHash and grayscale mean/std for each file."""
    def describe(f):
        with Image.open(raw / f) as img:
            h = str(imagehash.phash(img))
        gray = cv2.cvtColor(imread(raw / f), cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        return {"file": f, "phash": h, "gray_mean": round(float(gray.mean()), 2), "gray_std": round(float(gray.std()), 2)}
    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame(tqdm(pool.map(describe, files), total=len(files), desc="pHash"))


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
    """Group ids of the connected components of `pairs` (reference implementation used in tests)."""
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


def components(n, i, j):
    """Same result as union_find_groups, fast enough for millions of links."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    graph = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    _, group_ids = np.unique(labels, return_inverse=True)
    return group_ids


def load_embeddings(files):
    z = np.load(PROCESSED_DIR / "embeddings_resnet50.npz", allow_pickle=True)
    if list(z["files"]) != list(files):
        raise SystemExit("Embeddings are out of date; run embed_images.py first")
    return z["emb"].astype(np.float32)


def cosine_pairs(emb, threshold, chunk=1024):
    """All pairs (i < j) with cosine >= threshold (GPU if available), cached in data/processed/."""
    cache = PROCESSED_DIR / f"cosine_pairs_{int(round(threshold * 100)):03d}.npz"
    if cache.exists():
        z = np.load(cache)
        if "n" in z.files and int(z["n"]) == len(emb):
            return z["i"], z["j"]
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E = torch.from_numpy(emb).to(device)
    out_i, out_j = [], []
    for s in range(0, len(E), chunk):
        ii, jj = torch.nonzero(E[s:s + chunk] @ E.T >= threshold, as_tuple=True)
        keep = jj > ii + s
        out_i.append((ii[keep] + s).cpu().numpy().astype(np.int32))
        out_j.append(jj[keep].cpu().numpy().astype(np.int32))
    i, j = np.concatenate(out_i), np.concatenate(out_j)
    np.savez_compressed(cache, i=i, j=j, n=len(emb))
    return i, j


def link_pairs(files, phash_max, cos_with_phash, cos_alone, meta=META_DIR):
    """Index pairs (i, j) of `files` linked by the rule; reads near_pairs.csv and the embeddings."""
    idx = {f: k for k, f in enumerate(files)}
    near = pd.read_csv(Path(meta) / "near_pairs.csv")
    a, b = near["file_a"].map(idx).to_numpy(), near["file_b"].map(idx).to_numpy()
    emb = load_embeddings(files)
    close = near["distance"].to_numpy() <= phash_max
    a, b = a[close], b[close]
    cos = np.concatenate([(emb[a[s:s + 200000]] * emb[b[s:s + 200000]]).sum(1) for s in range(0, len(a), 200000)])
    keep = cos >= cos_with_phash
    ci, cj = cosine_pairs(emb, cos_alone)
    return np.concatenate([a[keep], ci]), np.concatenate([b[keep], cj])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--keep-pairs", type=int, default=16, help="max distance saved to near_pairs.csv")
    parser.add_argument("--phash-max", type=int, default=GROUP_RULE["phash_max"])
    parser.add_argument("--cos-with-phash", type=float, default=GROUP_RULE["cos_with_phash"])
    parser.add_argument("--cos-alone", type=float, default=GROUP_RULE["cos_alone"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw, meta = Path(args.raw), Path(args.meta)

    df = pd.read_csv(meta / "clean.csv")
    cache = meta / "phash.csv"
    cached = pd.read_csv(cache) if cache.exists() else None
    if cached is not None and "gray_mean" in cached and set(cached["file"]) == set(df["file"]):
        print(f"Loaded cached hashes from {cache}")
    else:
        cached = compute_hashes(df["file"].tolist(), raw, args.workers)
        cached.to_csv(cache, index=False)
    df = df.merge(cached, on="file")
    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)

    pairs = near_pairs(hashes, args.keep_pairs)
    pd.DataFrame({
        "file_a": df["file"].values[pairs[:, 0]],
        "file_b": df["file"].values[pairs[:, 1]],
        "distance": pairs[:, 2],
    }).to_csv(meta / "near_pairs.csv", index=False)
    print(f"Pairs with pHash distance <= {args.keep_pairs}: {len(pairs):,}")

    files = df["file"].tolist()
    i, j = link_pairs(files, args.phash_max, args.cos_with_phash, args.cos_alone, meta)
    print(f"Links (pHash <= {args.phash_max} and cosine >= {args.cos_with_phash}, or cosine >= {args.cos_alone}): {len(i):,}")
    df["group_id"] = components(len(df), i, j)
    df["group_size"] = df.groupby("group_id")["file"].transform("size")
    df["official_split"] = df["file"].str.split("/").str[0]
    df[["file", "label", "group_id", "group_size", "official_split"]].to_csv(meta / "groups.csv", index=False)

    groups = df.groupby("group_id")
    sizes = groups.size()
    print(f"\n{len(df)} images -> {len(sizes)} groups")
    print(f"  singletons: {(sizes == 1).sum()} | groups of 2-10: {((sizes > 1) & (sizes <= 10)).sum()} | "
          f"11-100: {((sizes > 10) & (sizes <= 100)).sum()} | >100: {(sizes > 100).sum()}")
    print(f"  largest groups: {sizes.sort_values(ascending=False).head(10).tolist()}")
    multi = groups["official_split"].nunique() > 1
    in_split_groups = df["group_id"].isin(multi[multi].index)
    print(f"  groups spanning official train and test: {multi.sum()} "
          f"({in_split_groups.sum()} images, {in_split_groups.mean():.1%})")


if __name__ == "__main__":
    main()
