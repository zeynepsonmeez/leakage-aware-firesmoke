"""Build a local review page for choosing hard negatives by hand.

Every normal image in the group-aware test split is shown (no model scores and no color rules, so
the selection does not depend on any model). The reviewer marks images that show clouds, fog/haze or
a sunset and exports the marks as CSV. The page and its thumbnails are written under
data/processed/hardneg_review/ (not tracked); open index.html in a browser.

A fourth button flags normal images that seem to contain real smoke or fire. Those images are kept
out of the hard negatives and listed separately for the label-noise analysis.

The exported CSV is turned into metadata/hard_negatives.csv and metadata/suspected_label_errors.csv
with --import <path to CSV>.
"""
import argparse
import html
import json
from pathlib import Path

import cv2
import pandas as pd

from common import META_DIR, PROCESSED_DIR, imread

CATEGORIES = [("cloud", "Bulut"), ("fog", "Sis / pus"), ("sunset", "Gün batımı"),
              ("label_error", "Etiket hatası?")]
HARD_NEGATIVE_CATS = ["cloud", "fog", "sunset"]

PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --bg:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --on:#2a78d6; --onink:#fff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --line:#3a3936; --on:#3987e5; }} }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:14px system-ui, sans-serif; }}
header {{ position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line);
         padding:10px 16px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; }}
header b {{ font-size:16px; }} .counts {{ color:var(--ink2); }}
button {{ font:inherit; border:1px solid var(--line); background:transparent; color:var(--ink);
         border-radius:6px; padding:3px 8px; cursor:pointer; }}
button.on {{ background:var(--on); border-color:var(--on); color:var(--onink); }}
main {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:12px; padding:16px; }}
figure {{ margin:0; border:1px solid var(--line); border-radius:8px; padding:6px; }}
figure.marked {{ border-color:var(--on); }}
img {{ width:100%; display:block; border-radius:4px; cursor:zoom-in; }}
figcaption {{ font-size:12px; color:var(--ink2); margin:4px 0; }}
.btns {{ display:flex; gap:4px; flex-wrap:wrap; }}
</style></head><body>
<header><b>{title}</b>
<span class="counts" id="counts"></span>
<button id="export">CSV indir</button>
<span class="counts">Görüntüye tıklayınca büyük hali açılır. Seçimler bu tarayıcıda otomatik kaydedilir.</span>
</header>
<main id="grid"></main>
<script>
const ITEMS = {items};
const CATS = {cats};
const KEY = {key};
let marks = {{}};
try {{ marks = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ marks = {{}}; }}
// Pre-filled suggestions (if any) are used until the reviewer changes something
if (!Object.keys(marks).length) marks = JSON.parse(JSON.stringify({initial}));
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(marks)); }} catch (e) {{}} }}
function updateCounts() {{
  const n = CATS.map(([k, name]) => name + ": " + Object.values(marks).filter(m => m[k]).length);
  const any = Object.values(marks).filter(m => CATS.some(([k]) => m[k])).length;
  document.getElementById("counts").textContent = ITEMS.length + " görüntü · seçilen " + any + " · " + n.join(" · ");
}}
const grid = document.getElementById("grid");
for (const it of ITEMS) {{
  const fig = document.createElement("figure");
  const img = document.createElement("img");
  img.loading = "lazy"; img.src = it.thumb; img.alt = it.file;
  img.onclick = () => window.open(it.thumb, "_blank");
  const cap = document.createElement("figcaption"); cap.textContent = it.name;
  const btns = document.createElement("div"); btns.className = "btns";
  const refresh = () => fig.classList.toggle("marked", CATS.some(([k]) => (marks[it.file] || {{}})[k]));
  for (const [k, name] of CATS) {{
    const b = document.createElement("button"); b.textContent = name;
    b.classList.toggle("on", !!(marks[it.file] || {{}})[k]);
    b.onclick = () => {{
      const m = marks[it.file] = marks[it.file] || {{}};
      m[k] = !m[k]; b.classList.toggle("on", m[k]); refresh(); save(); updateCounts();
    }};
    btns.appendChild(b);
  }}
  fig.append(img, cap, btns); refresh(); grid.appendChild(fig);
}}
updateCounts();
document.getElementById("export").onclick = () => {{
  const rows = ["file," + CATS.map(([k]) => k).join(",")];
  for (const it of ITEMS) {{
    const m = marks[it.file] || {{}};
    if (CATS.some(([k]) => m[k])) rows.push(it.file + "," + CATS.map(([k]) => m[k] ? 1 : 0).join(","));
  }}
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {{ type: "text/csv" }}));
  a.download = "hard_negative_marks.csv"; a.click();
}};
</script></body></html>
"""


def build(out, only=None, categories=CATEGORIES, key="hardneg-marks-v1", title="Zor negatif seçimi", draft=None):
    """Write the review page. `only` restricts it to a set of files (used for later review rounds);
    `draft` is an optional CSV (file, <categories>, reason) shown as pre-filled suggestions."""
    suggestions = pd.read_csv(draft).set_index("file") if draft else None
    initial = {}
    m = pd.read_csv(META_DIR / "manifest.csv")
    normals = m[(m["split_grouped"] == "test") & (m["label"] == 0)].sort_values(["group_id", "file"])
    if only is not None:
        normals = normals[normals["file"].isin(only)]
    thumbs = out / "img"
    thumbs.mkdir(parents=True, exist_ok=True)
    items = []
    for f in normals["file"]:
        name = Path(f).name
        dst = thumbs / name
        if not dst.exists():
            img = imread(PROCESSED_DIR / "short256" / f)
            h, w = img.shape[:2]
            img = cv2.resize(img, (480, round(h * 480 / w)), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(dst))
        caption = Path(f).stem
        if suggestions is not None and f in suggestions.index:
            s = suggestions.loc[f]
            initial[f] = {k: True for k, _ in categories if s.get(k, 0) == 1}
            caption += f" · öneri: {s['reason']}"
        items.append({"file": f, "name": html.escape(caption), "thumb": f"img/{name}"})
    page = PAGE.format(items=json.dumps(items), cats=json.dumps(categories, ensure_ascii=False),
                       key=json.dumps(key), title=html.escape(title),
                       initial=json.dumps({f: v for f, v in initial.items() if v}, ensure_ascii=False))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(items)} normal test images -> {out / 'index.html'}")


def import_marks(paths, label_error_means_none=False, split="split_grouped", out_name="hard_negatives.csv"):
    """Combine one or more exported CSVs; for a file marked in several rounds the last round wins.

    Only normal test images of `split` are kept: marks of images that are not in that test set (for
    example version-1 reviews of images that moved to training in version 2) are dropped.
    """
    rounds = [pd.read_csv(p) for p in paths]
    if label_error_means_none:
        # The reviewer used the fourth button for images unrelated to all categories, not for label
        # errors (checked on a random sample: none showed smoke or fire), so it is read as "none".
        for r in rounds:
            r["label_error"] = 0
    marks = pd.concat(rounds, ignore_index=True).drop_duplicates("file", keep="last")
    m = pd.read_csv(META_DIR / "manifest.csv")
    allowed = set(m.loc[(m[split] == "test") & (m["label"] == 0), "file"])
    if not set(m.loc[m["label"] == 0, "file"]) >= set(marks["file"]):
        raise SystemExit("some marked files are not normal images")
    dropped = (~marks["file"].isin(allowed)).sum()
    marks = marks[marks["file"].isin(allowed)]
    print(f"Kept marks for {len(marks)} normal test images of {split}; dropped {dropped} outside it")
    cats = [k for k, _ in CATEGORIES]
    for c in cats:
        marks[c] = marks[c].fillna(0).astype(int) if c in marks else 0
    marks = marks.sort_values("file")
    errors = marks[marks["label_error"] == 1]
    if len(errors):
        errors[["file"]].to_csv(META_DIR / "suspected_label_errors.csv", index=False)
    # An image that may contain real smoke or fire is not a clean negative
    hard = marks[(marks[HARD_NEGATIVE_CATS].sum(axis=1) > 0) & (marks["label_error"] == 0)]
    hard[["file"] + HARD_NEGATIVE_CATS].to_csv(META_DIR / out_name, index=False)
    print(f"Wrote {len(hard)} hard negatives to {META_DIR / out_name}")
    print(hard[HARD_NEGATIVE_CATS].sum().to_string())
    if len(errors):
        print(f"Wrote {len(errors)} suspected label errors to {META_DIR / 'suspected_label_errors.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import", dest="import_path", type=str, nargs="+", default=None,
                        help="CSV(s) exported from the review page, in review order")
    parser.add_argument("--label-error-means-none", action="store_true",
                        help="read the fourth button as 'none of the categories' instead of a label error")
    parser.add_argument("--round2", type=str, default=None,
                        help="first-round marks CSV; build a second page with only the images marked "
                             "'none' (fourth button), using the three hard-negative buttons only")
    parser.add_argument("--new-test", action="store_true",
                        help="build a page with the normal test images of split_grouped that were not in "
                             "the version-1 test set (never reviewed), using the three buttons only")
    parser.add_argument("--draft", default=None, help="with --new-test: CSV of suggested marks to pre-fill")
    parser.add_argument("--split", default="split_grouped", help="test split whose normals --import keeps")
    parser.add_argument("--out", default="hard_negatives.csv", help="output file name in metadata/")
    args = parser.parse_args()
    if args.import_path:
        import_marks([Path(p) for p in args.import_path], args.label_error_means_none, args.split, args.out)
    elif args.new_test:
        m = pd.read_csv(META_DIR / "manifest.csv")
        normal = m["label"] == 0
        new = set(m.loc[normal & (m["split_grouped"] == "test"), "file"]) - set(m.loc[normal & (m["split_grouped_v1"] == "test"), "file"])
        build(PROCESSED_DIR / ("hardneg_review_v2_draft" if args.draft else "hardneg_review_v2"), only=new,
              categories=[c for c in CATEGORIES if c[0] in HARD_NEGATIVE_CATS],
              key="hardneg-marks-v2-draft" if args.draft else "hardneg-marks-v2-new-test",
              title="Zor negatif kontrolü: yeni test kümesi" if args.draft else "Zor negatif seçimi: yeni test kümesi",
              draft=args.draft)
    elif args.round2:
        first = pd.read_csv(args.round2)
        none = first.loc[(first["label_error"] == 1) & (first[HARD_NEGATIVE_CATS].sum(axis=1) == 0), "file"]
        build(PROCESSED_DIR / "hardneg_review_round2", only=set(none),
              categories=[c for c in CATEGORIES if c[0] in HARD_NEGATIVE_CATS],
              key="hardneg-marks-round2", title="Zor negatif seçimi: 2. tur")
    else:
        build(PROCESSED_DIR / "hardneg_review")


if __name__ == "__main__":
    main()
