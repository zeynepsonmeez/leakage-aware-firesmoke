"""Human calibration of the near-duplicate rules (pHash distance and embedding cosine).

Builds a stratified sample of image pairs (bright/dark x pHash distance bins, plus pairs with a far
pHash but similar content, plus random pairs) and a local review page where each pair is marked
"same scene" or "different scene". The page shows no distances or similarities, so the verdicts do
not depend on the methods being calibrated. --import stores the verdicts with the pair metrics.

Outputs: metadata/review/calibration_pairs.csv (the sample), data/processed/pair_calibration/ (page),
         metadata/review/calibration_verdicts.csv (after --import)
"""
import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import META_DIR, PROCESSED_DIR, imread
from group_images import hamming
from hard_negative_review import PAGE

DARK = 40
PHASH_BINS = [(0, 2), (3, 5), (6, 8), (9, 10), (11, 12), (13, 16)]
PER_BIN = {"bright": 10, "dark": 8}
FAR_SIMILAR = {"bright": 15, "dark": 10}   # pHash > 16 but cosine >= 0.85
RANDOM = {"bright": 10, "dark": 7}
VERDICTS = [("same", "Aynı sahne"), ("different", "Farklı sahne")]


def load():
    z = np.load(PROCESSED_DIR / "embeddings_resnet50.npz", allow_pickle=True)
    files = list(z["files"])
    ph = pd.read_csv(META_DIR / "phash.csv").set_index("file").loc[files]
    hashes = np.array([int(h, 16) for h in ph["phash"]], dtype=np.uint64)
    return files, z["emb"].astype(np.float32), hashes, (ph["gray_mean"] < DARK).to_numpy()


def sample_pairs(seed):
    rng = np.random.default_rng(seed)
    files, emb, hashes, dark = load()
    idx = {f: i for i, f in enumerate(files)}
    near = pd.read_csv(META_DIR / "near_pairs.csv")
    a, b, d = near["file_a"].map(idx).to_numpy(), near["file_b"].map(idx).to_numpy(), near["distance"].to_numpy()
    rows = []
    for light, mask in (("bright", ~dark[a] & ~dark[b]), ("dark", dark[a] & dark[b])):
        for lo, hi in PHASH_BINS:
            cand = np.flatnonzero(mask & (d >= lo) & (d <= hi))
            for k in rng.choice(cand, min(PER_BIN[light], len(cand)), replace=False):
                rows.append((light, f"phash {lo}-{hi}", a[k], b[k]))
        # far pHash but similar content: nearest embedding neighbours of random queries
        pool = np.flatnonzero(~dark if light == "bright" else dark)
        queries = rng.choice(pool, min(3000, len(pool)), replace=False)
        found = []
        for q in queries:
            sims = emb[pool] @ emb[q]
            for j in pool[np.argsort(-sims)[1:6]]:
                if (emb[j] @ emb[q]) >= 0.85 and hamming(hashes[[q]], hashes[[j]])[0, 0] > 16:
                    found.append((q, j))
                    break
            if len(found) >= 4 * FAR_SIMILAR[light]:
                break
        for k in rng.choice(len(found), min(FAR_SIMILAR[light], len(found)), replace=False):
            rows.append((light, "phash >16, similar content", *found[k]))
        for _ in range(RANDOM[light]):
            i, j = rng.choice(pool, 2, replace=False)
            rows.append((light, "random", i, j))
    df = pd.DataFrame(rows, columns=["light", "stratum", "i", "j"])
    df["file_a"] = [files[i] for i in df["i"]]
    df["file_b"] = [files[j] for j in df["j"]]
    df["phash_distance"] = [int(hamming(hashes[[i]], hashes[[j]])[0, 0]) for i, j in zip(df["i"], df["j"])]
    df["cosine"] = [round(float(emb[i] @ emb[j]), 4) for i, j in zip(df["i"], df["j"])]
    df = df.drop(columns=["i", "j"]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "pair_id", [f"pair_{k:03d}" for k in range(len(df))])
    return df


def side_by_side(fa, fb, height=240):
    imgs = []
    for f in (fa, fb):
        img = imread(PROCESSED_DIR / "short256" / f)
        h, w = img.shape[:2]
        imgs.append(cv2.resize(img, (round(w * height / h), height), interpolation=cv2.INTER_AREA))
    return np.hstack([imgs[0], np.full((height, 8, 3), 255, np.uint8), imgs[1]])


def build(pairs):
    out = PROCESSED_DIR / "pair_calibration"
    (out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for n, r in enumerate(pairs.itertuples(), 1):
        name = f"{r.pair_id}.jpg"
        cv2.imencode(".jpg", side_by_side(r.file_a, r.file_b), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / "img" / name))
        # the page exports "file" as the row key, so the pair id goes there
        items.append({"file": r.pair_id, "name": html.escape(f"Çift {n}"), "thumb": f"img/{name}"})
    page = PAGE.format(items=json.dumps(items), cats=json.dumps(VERDICTS, ensure_ascii=False),
                       key=json.dumps("pair-calibration-v1"), title="Aynı sahne mi?", initial="{}")
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} pairs -> {out / 'index.html'}")


def import_verdicts(path):
    marks = pd.read_csv(path).rename(columns={"file": "pair_id"})
    for c in ("same", "different"):
        marks[c] = marks[c].fillna(0).astype(int) if c in marks else 0
    both = marks[(marks["same"] + marks["different"]) > 1]
    if len(both):
        raise SystemExit(f"{len(both)} pairs have both verdicts, e.g. {both['pair_id'].iloc[0]}")
    pairs = pd.read_csv(META_DIR / "review" / "calibration_pairs.csv")
    out = pairs.merge(marks[["pair_id", "same", "different"]], on="pair_id", how="left").fillna({"same": 0, "different": 0})
    out["verdict"] = np.select([out["same"] == 1, out["different"] == 1], ["same", "different"], "not reviewed")
    out.drop(columns=["same", "different"]).to_csv(META_DIR / "review" / "calibration_verdicts.csv", index=False)
    print(out["verdict"].value_counts().to_string())
    print(pd.crosstab([out["light"], out["stratum"]], out["verdict"]).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import", dest="import_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.import_path:
        import_verdicts(Path(args.import_path))
        return
    path = META_DIR / "review" / "calibration_pairs.csv"
    if path.exists():
        pairs = pd.read_csv(path)      # keep the sample fixed once it has been drawn
    else:
        pairs = sample_pairs(args.seed)
        pairs.to_csv(path, index=False)
    print(pairs.groupby(["light", "stratum"]).size().to_string())
    build(pairs)


if __name__ == "__main__":
    main()
