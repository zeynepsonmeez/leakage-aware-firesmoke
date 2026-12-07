"""Hand check of the model's confident disagreements: label error or model error?

Builds a local review page (data/processed/label_check/, not tracked) for the images where
MobileNetV3-Large disagrees with the label with probability >= 0.95 on the group-aware test set
(see error_analysis.py). Each image shows its label boxes, its label and the prediction. The
reviewer picks "label error", "model error" or "unsure"; --import turns the exported CSV into
metadata/label_check.csv and prints the share of each verdict.
"""
import argparse
import html
import json
from pathlib import Path

import cv2
import pandas as pd

from common import CLASS_NAMES, META_DIR, PROCESSED_DIR, ROOT
from error_analysis import draw
from hard_negative_review import PAGE

VERDICTS = [("label_error", "Etiket hatası"), ("model_error", "Model hatası"), ("unsure", "Emin değilim")]


def candidates(model):
    errors = pd.read_csv(ROOT / "outputs" / "tables" / f"errors_{model}_list.csv")
    return errors[errors["confident_disagreement"]].sort_values(["error", "file"])


def build(model, draft=None):
    """Write the page; `draft` is an optional CSV (file, verdict, reason) shown as pre-filled suggestions."""
    out = PROCESSED_DIR / "label_check"
    (out / "img").mkdir(parents=True, exist_ok=True)
    suggestions = pd.read_csv(draft).set_index("file") if draft else None
    names = dict(VERDICTS)
    items, initial = [], {}
    for r in candidates(model).itertuples():
        name = Path(r.file).name
        title = f"etiket: {CLASS_NAMES[r.label]}  model: {CLASS_NAMES[r.pred]} ({r.p_pred:.2f})"
        if suggestions is not None and r.file in suggestions.index:
            s = suggestions.loc[r.file]
            title += f" · öneri: {names[s['verdict']]}: {s['reason']}"
            initial[r.file] = {s["verdict"]: True}
        # Larger thumbnails than the error sheets, so that small flames and smoke can be judged
        cell = draw(r.file, Path(r.file).stem, width=720, height=405)
        cv2.imencode(".jpg", cell, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / "img" / name))
        items.append({"file": r.file, "name": html.escape(title), "thumb": f"img/{name}"})
    page = PAGE.format(items=json.dumps(items), cats=json.dumps(VERDICTS, ensure_ascii=False),
                       key=json.dumps("label-check-v1"), title="Etiket kontrolü",
                       initial=json.dumps(initial, ensure_ascii=False))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} confident disagreements -> {out / 'index.html'}")


def import_verdicts(path, model):
    marks = pd.read_csv(path)
    keys = [k for k, _ in VERDICTS]
    for k in keys:
        marks[k] = marks[k].fillna(0).astype(int) if k in marks else 0
    several = marks[marks[keys].sum(axis=1) > 1]
    if len(several):
        raise SystemExit(f"{len(several)} images have more than one verdict, e.g. {several['file'].iloc[0]}")
    marks["verdict"] = marks[keys].idxmax(axis=1)
    cand = candidates(model)[["file", "label", "pred", "p_pred", "error"]]
    out = cand.merge(marks[["file", "verdict"]], on="file", how="left").fillna({"verdict": "not reviewed"})
    out.to_csv(META_DIR / "label_check.csv", index=False)
    print(f"Wrote {len(out)} rows to {META_DIR / 'label_check.csv'}")
    print(out["verdict"].value_counts().to_string())
    print("\nBy error type:")
    print(pd.crosstab(out["error"], out["verdict"]).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mnv3_large")
    parser.add_argument("--import", dest="import_path", type=str, default=None,
                        help="CSV exported from the review page")
    parser.add_argument("--draft", type=str, default=None,
                        help="CSV with suggested verdicts (file, verdict, reason) to pre-fill the page")
    args = parser.parse_args()
    if args.import_path:
        import_verdicts(Path(args.import_path), args.model)
    else:
        build(args.model, args.draft)


if __name__ == "__main__":
    main()
