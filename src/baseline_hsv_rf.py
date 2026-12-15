"""Baseline: joint HSV color histogram + Random Forest.

For each split, the histogram size and min_samples_leaf are chosen on that split's validation set
(macro F1); the test set is only predicted with the chosen model.

Inputs:  metadata/manifest.csv, data/raw/
Outputs: data/processed/hsv_hist_<bins>_<size>.npz (feature cache)
         outputs/preds/hsv_rf/seed<seed>/<split>_{val,test}.csv
         outputs/tables/baseline_hsv_rf_tuning.csv, outputs/tables/baseline_hsv_rf_results.csv
         outputs/figures/fig_baseline_hsv_rf_confusion.{png,pdf}
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from tqdm import tqdm

from common import META_DIR, PROCESSED_DIR, RAW_DIR, ROOT, imread
from metrics import PROB_COLS, plot_confusions, summarize

SPLITS = ["split_official", "split_random", "split_grouped", "split_grouped_v1"]
BIN_OPTIONS = [(16, 4, 4), (32, 8, 8)]
LEAF_OPTIONS = [1, 5]


def hsv_histogram(img, bins, size):
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256])
    return (hist / hist.sum()).ravel().astype(np.float32)


def load_features(files, raw, bins, size, workers):
    cache = PROCESSED_DIR / f"hsv_hist_{'x'.join(map(str, bins))}_{size}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["files"]) == list(files):
            return z["X"]
    with ThreadPoolExecutor(workers) as pool:
        X = np.stack(list(tqdm(pool.map(lambda f: hsv_histogram(imread(raw / f), bins, size), files),
                               total=len(files), desc=f"HSV {bins}")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, files=np.array(files, dtype=object))
    return X


def predictions(model, X, df):
    out = df[["file", "label"]].reset_index(drop=True).copy()
    proba = model.predict_proba(X)
    for k, col in enumerate(PROB_COLS):
        out[col] = proba[:, list(model.classes_).index(k)].round(5)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--size", type=int, default=224, help="images are resized to size x size")
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random Forest seeds")
    parser.add_argument("--splits", nargs="+", default=SPLITS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    df = pd.read_csv(Path(args.meta) / "manifest.csv")
    files = df["file"].tolist()
    feats = {b: load_features(files, Path(args.raw), b, args.size, args.workers) for b in BIN_OPTIONS}

    tables, figures = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
    for d in (tables, figures):
        d.mkdir(parents=True, exist_ok=True)

    tuning, results, test_preds = [], [], {}
    for seed, split in product(args.seeds, args.splits):
        preds_dir = ROOT / "outputs" / "preds" / "hsv_rf" / f"seed{seed}"
        preds_dir.mkdir(parents=True, exist_ok=True)
        idx = {s: np.flatnonzero(df[split].to_numpy() == s) for s in ("train", "val", "test")}
        y = df["label"].to_numpy()
        best = None
        for bins, leaf in product(BIN_OPTIONS, LEAF_OPTIONS):
            X = feats[bins]
            model = RandomForestClassifier(n_estimators=args.trees, min_samples_leaf=leaf, max_features="sqrt",
                                           class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
            model.fit(X[idx["train"]], y[idx["train"]])
            f1 = f1_score(y[idx["val"]], model.predict(X[idx["val"]]), average="macro")
            tuning.append({"seed": seed, "split": split, "bins": "x".join(map(str, bins)), "min_samples_leaf": leaf,
                           "val_macro_f1": round(f1, 4)})
            print(f"seed {seed} {split:17s} bins={bins} leaf={leaf}: val macro F1 = {f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, bins, leaf, model)
        _, bins, leaf, model = best
        X = feats[bins]
        for subset in ("val", "test"):
            p = predictions(model, X[idx[subset]], df.iloc[idx[subset]])
            p.to_csv(preds_dir / f"{split}_{subset}.csv", index=False)
            row = {"model": "hsv_rf", "seed": seed, "split": split, "subset": subset, "bins": "x".join(map(str, bins)),
                   "min_samples_leaf": leaf}
            row.update(summarize(p))
            results.append(row)
            if subset == "test" and seed == args.seeds[0]:
                test_preds[split] = p

    pd.DataFrame(tuning).to_csv(tables / "baseline_hsv_rf_tuning.csv", index=False)
    res = pd.DataFrame(results)
    res.to_csv(tables / "baseline_hsv_rf_results.csv", index=False)
    plot_confusions(test_preds, "HSV histogram + Random Forest: test confusion matrices (row-normalized)",
                    figures / "fig_baseline_hsv_rf_confusion")

    pd.set_option("display.width", 180)
    print("\nResults (argmax decision):")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
