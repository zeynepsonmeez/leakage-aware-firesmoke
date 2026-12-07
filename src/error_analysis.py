"""Error analysis of one model on the group-aware test set (argmax decision).

Error types:
  false alarm   normal image predicted as fire or smoke
  missed        fire or smoke image predicted as normal
  wrong type    fire predicted as smoke or smoke as fire
Suspected label errors are images the model gets "wrong" with probability >= --confident; they are
either confident model mistakes or real label mistakes, which only a visual check can tell apart.

Outputs: outputs/tables/errors_<model>_{list,breakdown}.csv
         outputs/presentation/errors_<model>_*.png (contain dataset images, kept local)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import CLASS_NAMES, META_DIR, PROCESSED_DIR, RAW_DIR, ROOT, imread
from metrics import PROB_COLS

LABEL_TO_YOLO = {2: "1", 1: "0"}                     # project label -> YOLO class id of its boxes
BOX_COLORS = {"1": (52, 104, 235), "0": (122, 175, 27)}  # BGR: fire orange, smoke green


def error_type(label, pred):
    if label == pred:
        return "correct"
    if label == 0:
        return "false alarm"
    if pred == 0:
        return "missed"
    return "wrong type"


def draw(file, title, width=360, height=203):
    img = imread(PROCESSED_DIR / "short256" / file)
    h, w = img.shape[:2]
    label_file = (RAW_DIR / file).parent.parent / "labels" / (Path(file).stem + ".txt")
    for line in label_file.read_text().splitlines():
        if not line.strip():
            continue
        k, x, y, bw, bh = line.split()
        x, y, bw, bh = map(float, (x, y, bw, bh))
        cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)), (int((x + bw / 2) * w), int((y + bh / 2) * h)),
                      BOX_COLORS[k], 2)
    # Fit into a fixed width x height box so that one portrait image cannot stretch a whole row
    s = min(width / w, height / h)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cell = np.full((height + 22, width, 3), 255, np.uint8)
    cell[22:22 + img.shape[0], :img.shape[1]] = img
    cv2.putText(cell, title, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return cell


def sheet(rows, path, per_row=5):
    if rows.empty:
        return
    cells = [draw(r.file, f"{Path(r.file).stem} {CLASS_NAMES[r.label]}->{CLASS_NAMES[r.pred]} {r.p_pred:.2f}")
             for r in rows.itertuples()]
    h = max(c.shape[0] for c in cells)
    cells = [np.vstack([c, np.full((h - c.shape[0], c.shape[1], 3), 255, np.uint8)]) for c in cells]
    while len(cells) % per_row:
        cells.append(np.full_like(cells[0], 255))
    grid = np.vstack([np.hstack(cells[i:i + per_row]) for i in range(0, len(cells), per_row)])
    cv2.imencode(".png", grid)[1].tofile(str(path))
    print(f"  saved {path.name} ({len(rows)} images)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mnv3_large")
    parser.add_argument("--confident", type=float, default=0.95)
    parser.add_argument("--dark-threshold", type=float, default=40)
    parser.add_argument("--per-sheet", type=int, default=25)
    args = parser.parse_args()

    pr = pd.read_csv(ROOT / "outputs" / "preds" / args.model / "split_grouped_test.csv")
    meta = (pd.read_csv(META_DIR / "manifest.csv")[["file", "source", "group_id", "label_box_side"]]
            .merge(pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]], on="file"))
    df = pr.merge(meta, on="file")
    probs = df[PROB_COLS].to_numpy()
    df["pred"] = probs.argmax(1)
    df["p_pred"] = probs.max(1).round(4)
    df["error"] = [error_type(l, p) for l, p in zip(df["label"], df["pred"])]
    df["dark"] = df["gray_mean"] < args.dark_threshold
    df["box_px_224"] = (df["label_box_side"] * 224).round(1)

    hard = pd.read_csv(META_DIR / "hard_negatives.csv").set_index("file")
    df["hard_negative"] = df["file"].map(
        lambda f: "+".join(c for c in ("cloud", "fog", "sunset") if f in hard.index and hard.loc[f, c]) or "")
    # Images marked "none" in the first review round (fourth button) and not picked in a later round
    first_round = META_DIR / "review" / "hard_negative_marks_2026-12-04.csv"
    unrelated = set()
    if first_round.exists():
        m = pd.read_csv(first_round)
        none = (m["label_error"] == 1) & (m[["cloud", "fog", "sunset"]].sum(axis=1) == 0)
        unrelated = set(m.loc[none, "file"]) - set(hard.index)
    df["reviewer_unrelated"] = df["file"].isin(unrelated)
    df["confident_disagreement"] = (df["error"] != "correct") & (df["p_pred"] >= args.confident)

    errors = df[df["error"] != "correct"].sort_values(["error", "p_pred"], ascending=[True, False])
    cols = ["file", "source", "label", "pred", "p_pred", "error", "dark", "box_px_224", "hard_negative",
            "reviewer_unrelated", "confident_disagreement", "group_id"] + PROB_COLS
    tables = ROOT / "outputs" / "tables"
    errors[cols].to_csv(tables / f"errors_{args.model}_list.csv", index=False)

    # Breakdowns: error rate within each subgroup
    normals = df[df["label"] == 0].copy()
    normals["subgroup"] = np.select(
        [normals["hard_negative"] != "", normals["reviewer_unrelated"]], ["hard negative", "reviewer: unrelated"],
        "other normal")
    positives = df[df["label"] > 0].copy()
    positives["size"] = pd.cut(positives["box_px_224"], [0, 8, 16, np.inf], right=False,
                               labels=["< 8 px", "8-16 px", "> 16 px"])
    rows = []

    def add(kind, frame, by, flag):
        for key, part in frame.groupby(by, observed=True):
            rows.append({"analysis": kind, "by": by, "value": key, "n": len(part),
                         "errors": int(flag(part).sum()), "rate": round(flag(part).mean(), 4)})

    is_alarm = lambda p: p["pred"] > 0
    add("false alarm", normals, "source", is_alarm)
    add("false alarm", normals, "subgroup", is_alarm)
    add("false alarm", normals, "dark", is_alarm)
    is_missed = lambda p: p["pred"] == 0
    add("missed", positives, "source", is_missed)
    add("missed", positives, "size", is_missed)
    add("missed", positives, "dark", is_missed)
    add("wrong type", positives, "label", lambda p: (p["pred"] > 0) & (p["pred"] != p["label"]))
    breakdown = pd.DataFrame(rows)
    breakdown.to_csv(tables / f"errors_{args.model}_breakdown.csv", index=False)

    pd.set_option("display.width", 160)
    print(f"{args.model} on the group-aware test set ({len(df)} images)")
    print(df["error"].value_counts().to_string())
    print(f"confident disagreements (p >= {args.confident}): {int(df['confident_disagreement'].sum())}")
    print("\n" + breakdown.to_string(index=False))

    out = ROOT / "outputs" / "presentation"
    out.mkdir(parents=True, exist_ok=True)
    print("\nSheets:")
    sheet(errors[errors["error"] == "false alarm"].head(args.per_sheet), out / f"errors_{args.model}_false_alarms.png")
    sheet(errors[errors["error"] == "missed"].head(args.per_sheet), out / f"errors_{args.model}_missed.png")
    sheet(errors[errors["error"] == "wrong type"].head(args.per_sheet), out / f"errors_{args.model}_wrong_type.png")
    sheet(errors[errors["confident_disagreement"]].head(50), out / f"errors_{args.model}_confident.png")


if __name__ == "__main__":
    main()
