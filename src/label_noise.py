"""Dataset-wide label-noise estimate from a blind, class-stratified random sample.

Unlike label_check.py, which reviews the model's confident errors, this sample is drawn without any
model: --per-class images of each class at random from the whole dataset. The review page shows the
image, its boxes and its label, but no prediction and no suggestion. The reviewer marks "label
correct", "should be normal/smoke/fire" or "unsure". --import estimates the error rate per class
(Wilson 95% interval) and for the whole dataset by weighting the classes with their frequency.

Outputs: metadata/review/label_noise_sample.csv, data/processed/label_noise/ (page),
         metadata/label_noise.csv and outputs/tables/label_noise.csv (after --import)
"""
import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import CLASS_NAMES, META_DIR, PROCESSED_DIR, ROOT
from error_analysis import draw
from hard_negative_review import PAGE

VERDICTS = [("correct", "Etiket doğru"), ("should_normal", "Olmalı: normal"), ("should_smoke", "Olmalı: duman"),
            ("should_fire", "Olmalı: ateş"), ("unsure", "Emin değilim")]
PER_CLASS = {0: 70, 1: 65, 2: 65}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def build(seed):
    path = META_DIR / "review" / "label_noise_sample.csv"
    m = pd.read_csv(META_DIR / "manifest.csv")
    if path.exists():
        sample = pd.read_csv(path)                  # keep the sample fixed once drawn
    else:
        parts = [m[m["label"] == k].sample(n, random_state=seed) for k, n in PER_CLASS.items()]
        sample = pd.concat(parts).sample(frac=1, random_state=seed)[["file", "label"]].reset_index(drop=True)
        sample.to_csv(path, index=False)
    out = PROCESSED_DIR / "label_noise"
    (out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for n, r in enumerate(sample.itertuples(), 1):
        name = Path(r.file).name
        cell = draw(r.file, f"{n}. {Path(r.file).stem}", width=720, height=405)
        cv2.imencode(".jpg", cell, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / "img" / name))
        items.append({"file": r.file, "name": html.escape(f"{n}. mevcut etiket: {CLASS_NAMES[r.label]}"),
                      "thumb": f"img/{name}"})
    page = PAGE.format(items=json.dumps(items), cats=json.dumps(VERDICTS, ensure_ascii=False),
                       key=json.dumps("label-noise-v1"), title="Etiket doğru mu?", initial="{}")
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} images -> {out / 'index.html'}")


def import_verdicts(path):
    marks = pd.read_csv(path)
    keys = [k for k, _ in VERDICTS]
    for k in keys:
        marks[k] = marks[k].fillna(0).astype(int) if k in marks else 0
    several = marks[marks[keys].sum(axis=1) > 1]
    if len(several):
        raise SystemExit(f"{len(several)} images have more than one verdict, e.g. {several['file'].iloc[0]}")
    marks["verdict"] = marks[keys].idxmax(axis=1)
    sample = pd.read_csv(META_DIR / "review" / "label_noise_sample.csv")
    out = sample.merge(marks[["file", "verdict"]], on="file", how="left").fillna({"verdict": "not reviewed"})
    should = {"should_normal": 0, "should_smoke": 1, "should_fire": 2}
    # "should be X" where X equals the current label is treated as correct
    out["error"] = [v in should and should[v] != l for v, l in zip(out["verdict"], out["label"])]
    out.to_csv(META_DIR / "label_noise.csv", index=False)

    freq = pd.read_csv(META_DIR / "manifest.csv")["label"].value_counts(normalize=True)
    rows, weighted = [], 0.0
    for k in sorted(CLASS_NAMES):
        part = out[(out["label"] == k) & out["verdict"].isin(keys)]
        decided = part[part["verdict"] != "unsure"]
        e, n = int(decided["error"].sum()), len(decided)
        lo, hi = wilson(e, n)
        rate = e / n if n else np.nan
        weighted += freq[k] * rate
        rows.append({"label": CLASS_NAMES[k], "reviewed": len(part), "unsure": int((part["verdict"] == "unsure").sum()),
                     "errors": e, "error_rate": round(rate, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "most_common_correction": decided.loc[decided["error"], "verdict"].mode().iat[0]
                     if decided["error"].any() else ""})
    table = pd.DataFrame(rows)
    table.loc[len(table)] = {"label": "dataset (class-weighted)", "error_rate": round(weighted, 4)}
    table.to_csv(ROOT / "outputs" / "tables" / "label_noise.csv", index=False)
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import", dest="import_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.import_path:
        import_verdicts(Path(args.import_path))
    else:
        build(args.seed)


if __name__ == "__main__":
    main()
