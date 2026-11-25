"""Convert D-Fire YOLO box labels into image-level labels.

Rule: an image with at least one fire box is "fire" (fire has priority, including images that
also contain smoke), an image with only smoke boxes is "smoke", and an image without boxes is
"normal". The YOLO class ids for fire and smoke are inferred from the box counts published in
the D-Fire README and checked before anything is written.

Output: metadata/labels.csv
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import DFIRE_BOX_COUNTS, DFIRE_IMAGE_COUNTS, IMAGE_EXTS, META_DIR, RAW_DIR, CLASS_NAMES


def find_label_file(img_path, labels_by_stem):
    # D-Fire keeps images and labels in sibling "images/" and "labels/" folders
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        candidate = Path(*parts).with_suffix(".txt")
        if candidate.exists():
            return candidate
    candidate = img_path.with_suffix(".txt")
    if candidate.exists():
        return candidate
    matches = labels_by_stem.get(img_path.stem, [])
    return matches[0] if len(matches) == 1 else None


def parse_label_file(path, tolerance=0.1):
    """Return (class ids, number of malformed lines, number of clipped boxes, box short sides).

    Some D-Fire boxes cover the whole frame and overshoot the [0, 1] range slightly. Only the
    presence of a box matters for image-level labels, so overshoots within `tolerance` are counted
    as valid (clipped) boxes; anything further out of range is treated as malformed.
    The short side of each box (relative to the image, after clipping) is returned per box.
    """
    ids, bad, clipped, sides = [], 0, 0, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            cls = int(fields[0])
            coords = [float(v) for v in fields[1:]]
        except ValueError:
            bad += 1
            continue
        if len(coords) != 4 or not all(-tolerance <= v <= 1.0 + tolerance for v in coords):
            bad += 1
            continue
        if not all(0.0 <= v <= 1.0 for v in coords):
            clipped += 1
        ids.append(cls)
        sides.append(min(min(coords[2], 1.0), min(coords[3], 1.0)))
    return ids, bad, clipped, sides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--fire-id", type=int, default=None, help="override the inferred YOLO id for fire")
    args = parser.parse_args()

    raw = Path(args.raw)
    images = sorted(p for p in raw.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found under {raw}")

    labels_by_stem = {}
    for p in raw.rglob("*.txt"):
        labels_by_stem.setdefault(p.stem, []).append(p)

    rows, box_counts = [], Counter()
    for img in images:
        label_path = find_label_file(img, labels_by_stem)
        if label_path is None:
            rows.append({"file": img.relative_to(raw).as_posix(), "ids": [], "sides": [], "bad_lines": 0,
                         "clipped": 0, "label_status": "missing"})
            continue
        ids, bad, clipped, sides = parse_label_file(label_path)
        box_counts.update(ids)
        rows.append({
            "file": img.relative_to(raw).as_posix(),
            "ids": ids,
            "sides": sides,
            "bad_lines": bad,
            "clipped": clipped,
            "label_status": "malformed" if bad else "ok",
        })

    print(f"Images found: {len(images)}")
    print(f"Boxes per YOLO class id: {dict(sorted(box_counts.items()))}")

    if args.fire_id is not None:
        fire_id = args.fire_id
    else:
        by_count = {n: cid for cid, n in box_counts.items()}
        if DFIRE_BOX_COUNTS["fire"] not in by_count:
            raise SystemExit("Could not match box counts to the D-Fire README; rerun with --fire-id")
        fire_id = by_count[DFIRE_BOX_COUNTS["fire"]]
    smoke_ids = [cid for cid in box_counts if cid != fire_id]
    if len(smoke_ids) != 1:
        raise SystemExit(f"Expected exactly two YOLO class ids, found {sorted(box_counts)}")
    smoke_id = smoke_ids[0]
    print(f"Inferred mapping: fire = {fire_id}, smoke = {smoke_id}")

    records = []
    for r in rows:
        n_fire = r["ids"].count(fire_id)
        n_smoke = r["ids"].count(smoke_id)
        if n_fire and n_smoke:
            category = "fire_and_smoke"
        elif n_fire:
            category = "fire_only"
        elif n_smoke:
            category = "smoke_only"
        else:
            category = "none"
        label = 2 if n_fire else (1 if n_smoke else 0)
        fire_side = max((s for c, s in zip(r["ids"], r["sides"]) if c == fire_id), default=np.nan)
        smoke_side = max((s for c, s in zip(r["ids"], r["sides"]) if c == smoke_id), default=np.nan)
        records.append({
            "file": r["file"],
            "label": label,
            "label_name": CLASS_NAMES[label],
            "n_fire_boxes": n_fire,
            "n_smoke_boxes": n_smoke,
            "dfire_category": category,
            "label_status": r["label_status"],
            "bad_label_lines": r["bad_lines"],
            "clipped_boxes": r["clipped"],
            # short side of the largest box, relative to the image (multiply by input size for pixels)
            "fire_box_side": round(fire_side, 5),
            "smoke_box_side": round(smoke_side, 5),
            # same measure for the class that defines the image label (empty for normal images)
            "label_box_side": round(fire_side if label == 2 else (smoke_side if label == 1 else np.nan), 5),
            "third_party": r["file"].rsplit("/", 1)[-1].startswith("PublicDataset"),
        })

    df = pd.DataFrame(records)
    meta = Path(args.meta)
    meta.mkdir(parents=True, exist_ok=True)
    out = meta / "labels.csv"
    df.to_csv(out, index=False)

    print("\nD-Fire categories, valid labels only (found vs README):")
    found = df.loc[df["label_status"] == "ok", "dfire_category"].value_counts()
    for cat, expected in DFIRE_IMAGE_COUNTS.items():
        n = int(found.get(cat, 0))
        print(f"  {cat:15s} {n:6d}  expected {expected:6d}  {'OK' if n == expected else 'MISMATCH'}")
    print("\nProject classes:")
    print(df["label_name"].value_counts().to_string())
    print(f"\nLabel status: {df['label_status'].value_counts().to_dict()}")
    print(f"Boxes clipped to [0, 1]: {int(df['clipped_boxes'].sum())} in {int((df['clipped_boxes'] > 0).sum())} images")
    print(f"Third-party (PublicDataset) images: {int(df['third_party'].sum())}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
