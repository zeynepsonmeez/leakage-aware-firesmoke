"""Compare candidate near-duplicate rules (pHash distance and ResNet50 cosine) before re-grouping.

For each rule: number of groups, sizes and source mix of the largest groups, agreement with the
author's calibration verdicts, and how many test images of the current group-aware split would have
a training near-duplicate under that rule (leakage hidden from the version-1 grouping).

Inputs:  metadata/near_pairs.csv (pHash pairs <= 16), data/processed/embeddings_resnet50.npz,
         metadata/review/calibration_verdicts.csv, metadata/manifest.csv
Output:  outputs/tables/grouping_rules.csv
"""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
import pandas as pd

from common import META_DIR, PROCESSED_DIR, ROOT
from group_images import components, cosine_pairs

DARK = 40
# (name, max pHash distance, min cosine together with pHash, cosine that links on its own)
RULES = [("v1", None, None, None), ("A", 10, 0.5, 0.90), ("B", 12, 0.5, 0.90), ("C", 16, 0.5, 0.90)]


def load():
    z = np.load(PROCESSED_DIR / "embeddings_resnet50.npz", allow_pickle=True)
    files = list(z["files"])
    meta = (pd.read_csv(META_DIR / "manifest.csv").set_index("file").loc[files]
            .join(pd.read_csv(META_DIR / "phash.csv").set_index("file")["gray_mean"]))
    return files, z["emb"], meta


def main():
    files, emb, meta = load()
    n = len(files)
    idx = {f: k for k, f in enumerate(files)}
    dark = (meta["gray_mean"] < DARK).to_numpy()
    E = emb.astype(np.float32)

    near = pd.read_csv(META_DIR / "near_pairs.csv")
    pa, pb, pd_ = near["file_a"].map(idx).to_numpy(), near["file_b"].map(idx).to_numpy(), near["distance"].to_numpy()
    pcos = np.concatenate([(E[pa[s:s + 200000]] * E[pb[s:s + 200000]]).sum(1) for s in range(0, len(pa), 200000)])
    ci, cj = cosine_pairs(emb.astype(np.float32), 0.90)
    print(f"pHash pairs <= 16: {len(pa):,} | cosine >= 0.90 pairs: {len(ci):,}")

    calib = pd.read_csv(META_DIR / "review" / "calibration_verdicts.csv")
    split = meta["split_grouped"].to_numpy()
    rows = []
    for name, pmax, cmin, calone in RULES:
        if name == "v1":
            both = dark[pa] | dark[pb]
            keep = pd_ <= np.where(both, 2, 10)
            i, j = pa[keep], pb[keep]
            linked = lambda d, c, light: d <= (2 if light == "dark" else 10)
        else:
            keep = (pd_ <= pmax) & (pcos >= cmin)
            i, j = np.concatenate([pa[keep], ci]), np.concatenate([pb[keep], cj])
            linked = lambda d, c, light, pmax=pmax, cmin=cmin, calone=calone: (d <= pmax and c >= cmin) or c >= calone
        groups = components(n, i, j)
        sizes = np.bincount(groups)
        order = np.argsort(-sizes)
        largest = meta.iloc[np.flatnonzero(groups == order[0])]
        agree = np.mean([linked(r.phash_distance, r.cosine, r.light) == (r.verdict == "same") for r in calib.itertuples()])
        # test images of the current group-aware split that are linked to a training image under this rule
        cross = (split[i] == "test") & (split[j] == "train") | (split[i] == "train") & (split[j] == "test")
        leaked = np.zeros(n, bool)
        leaked[i[cross]] = True
        leaked[j[cross]] = True
        test = split == "test"
        rows.append({
            "rule": name, "edges": len(i), "groups": len(sizes), "singletons": int((sizes == 1).sum()),
            "largest_5": " ".join(str(s) for s in sizes[order[:5]]),
            "images_in_groups_over_500": int(sizes[sizes > 500].sum()),
            "largest_group_sources": " ".join(f"{k}:{v}" for k, v in largest["source"].value_counts().items()),
            "calibration_agreement": round(agree, 3),
            "v1_grouped_test_leaked": round(leaked[test].mean(), 4),
            "v1_grouped_test_leaked_dark": round(leaked[test & dark].mean(), 4),
            "v1_grouped_test_leaked_bright": round(leaked[test & ~dark].mean(), 4),
        })
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "outputs" / "tables" / "grouping_rules.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
