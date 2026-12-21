"""Run MobileNetV3 fire/smoke/normal inference on a single image or folder.

Preprocessing matches training exactly:
  1. Resize the short side to 256 px (or 432 px for 384x384 models), keeping aspect ratio,
     with cache_images.resize_short_side (INTER_AREA down, INTER_CUBIC up).
  2. Re-encode and decode in memory as JPEG (quality 95), matching cache_images.py;
     disable with --no-jpeg.
  3. Squash to size x size without cropping (v2.Resize with antialias=True) so flames near
     the edges are preserved.
  4. Scale to [0, 1] float32 and normalize with ImageNet MEAN and STD from train_mnv3.py.

By default, --weights points to outputs/models/mnv3_large_split_grouped_seed42.pt.
Model weights are not tracked in git; either train them with train_mnv3.py or download
them from the repository's GitHub Releases page into outputs/models/.

Examples (run from src/):
  python predict.py ../data/raw/test/images/AoF06723.jpg
  python predict.py path/to/folder --save-dir ../data/processed/pred_vis
  python predict.py --check-consistency
  python predict.py --make-screens
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torchvision.transforms import v2

from cache_images import JPEG_QUALITY, resize_short_side
from common import CLASS_NAMES, IMAGE_EXTS, META_DIR, PROCESSED_DIR, RAW_DIR, ROOT, imread
from metrics import PROB_COLS
from train_mnv3 import ARCHS, MEAN, STD, build_model

DEFAULT_WEIGHTS = ROOT / "outputs" / "models" / "mnv3_large_split_grouped_seed42.pt"
INK, INK_2 = "#0b0b0b", "#52514e"
OK_COLOR, ERR_COLOR = "#1baf7a", "#d63b2a"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "text.color": INK,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def infer_arch(weights_path):
    return "small" if "small" in Path(weights_path).name.lower() else "large"


def infer_size(weights_path):
    return 384 if "_384" in Path(weights_path).name else 224


def default_short_side(size):
    return 432 if size == 384 else 256


def infer_pred_csv(weights_path):
    """Map a standard checkpoint filename to its saved test prediction CSV."""
    m = re.match(r"^(mnv3_(?:small|large)(?:_\d+)?)_(split_[a-z0-9_]+)_seed(\d+)$",
                 Path(weights_path).stem)
    if not m:
        return None
    run, split, seed = m.groups()
    return ROOT / "outputs" / "preds" / run / f"seed{seed}" / f"{split}_test.csv", split


def make_transform(size):
    return v2.Compose([
        v2.Resize((size, size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


def preprocess_bgr(img_bgr, short_side, tfm, jpeg_q95=True):
    """Apply cache_images short-side resize (and optional JPEG q95 round-trip) + eval transform."""
    resized = resize_short_side(img_bgr, short_side) if short_side is not None else img_bgr
    if jpeg_q95 and short_side is not None:
        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise ValueError("Failed to JPEG-encode image in memory.")
        resized = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    return tfm(tensor)


def load_model(weights_path, arch, device):
    weights_path = Path(weights_path)
    if not weights_path.exists():
        print(
            f"Error: weights file not found: {weights_path}\n"
            "Model weights (.pt) are not tracked in git. Place the checkpoint under\n"
            "outputs/models/ (download from the repository's GitHub Releases page,\n"
            "or train it with src/train_mnv3.py). To reproduce tables and charts\n"
            "without weights or images, run `python evaluate.py` using outputs/preds/.",
            file=sys.stderr,
        )
        sys.exit(1)
    model = build_model(arch, pretrained=False).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_paths(paths, model, device, size, short_side, batch_size=64, jpeg_q95=True):
    """Return an (N, 3) float32 array of [p_normal, p_smoke, p_fire] probabilities."""
    tfm = make_transform(size)
    probs = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i + batch_size]
        tensors = []
        for p in batch_paths:
            img = imread(p)
            if img is None:
                raise ValueError(f"Could not read image: {p}")
            tensors.append(preprocess_bgr(img, short_side, tfm, jpeg_q95=jpeg_q95))
        x = torch.stack(tensors).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.empty((0, 3), dtype=np.float32)


def collect_inputs(target):
    target = Path(target)
    if not target.exists():
        print(f"Error: input path not found: {target}", file=sys.stderr)
        sys.exit(1)
    if target.is_file():
        return [target]
    files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"Error: no supported images found in {target}", file=sys.stderr)
        sys.exit(1)
    return files


def save_annotated(path, prob, out_path):
    """Save the original image uncropped below a clean banner with class probabilities."""
    img = imread(path)
    if img is None:
        return
    pred_id = int(prob.argmax())
    pred_name = CLASS_NAMES[pred_id]
    text = f"pred: {pred_name}  |  N {prob[0]:.3f}  S {prob[1]:.3f}  F {prob[2]:.3f}"
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    banner_h = max(32, min(56, round(h * 0.08)))
    scale = 0.55
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    min_w = max(w, tw + 20)
    if tw + 20 > w:
        scale = max(0.38, scale * (w - 16) / max(1, tw))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        min_w = max(w, tw + 16)
    canvas = np.full((h + banner_h, min_w, 3), 255, dtype=np.uint8)
    x_img = (min_w - w) // 2
    canvas[banner_h:, x_img:x_img + w] = img
    ty = (banner_h + th) // 2
    cv2.putText(canvas, text, (10, ty), font, scale, (20, 20, 20), thickness, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix if out_path.suffix.lower() in (".png", ".jpg", ".jpeg") else ".png"
    target = out_path.with_suffix(ext)
    ok, buf = cv2.imencode(ext, canvas)
    if ok:
        buf.tofile(str(target))


def check_consistency(weights_path, model, device, size, short_side, batch_size, jpeg_q95=True):
    inferred = infer_pred_csv(weights_path)
    if inferred is None:
        csv_path = ROOT / "outputs" / "preds" / "mnv3_large" / "seed42" / "split_grouped_test.csv"
        split = "split_grouped"
    else:
        csv_path, split = inferred
    if not csv_path.exists():
        print(f"Error: saved prediction CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)
    saved = pd.read_csv(csv_path)
    paths = [RAW_DIR / f for f in saved["file"]]
    live_probs = predict_paths(paths, model, device, size, short_side,
                               batch_size=batch_size, jpeg_q95=jpeg_q95)
    saved_probs = saved[PROB_COLS].to_numpy(dtype=np.float32)
    labels = saved["label"].to_numpy()

    live_pred = live_probs.argmax(axis=1)
    saved_pred = saved_probs.argmax(axis=1)
    agree = int((live_pred == saved_pred).sum())
    n = len(saved)
    diff = np.abs(live_probs - saved_probs)
    live_f1 = f1_score(labels, live_pred, average="macro")
    saved_f1 = f1_score(labels, saved_pred, average="macro")
    mode_label = f"raw + jpeg q{JPEG_QUALITY}" if jpeg_q95 else "raw (no jpeg) "
    print(f"Consistency check on {split} test ({n} images) vs {csv_path.relative_to(ROOT)}:")
    print(f"  {mode_label} : agree {agree}/{n} ({agree / n:.2%}), "
          f"max |diff| {diff.max():.6f}, mean |diff| {diff.mean():.6f}, "
          f"macro F1 {live_f1:.4f} (saved {saved_f1:.4f})")

    cache_dir = PROCESSED_DIR / f"short{short_side}"
    if cache_dir.exists():
        cache_paths = [cache_dir / f for f in saved["file"]]
        if all(p.exists() for p in cache_paths):
            cache_probs = predict_paths(cache_paths, model, device, size, short_side=None,
                                        batch_size=batch_size, jpeg_q95=False)
            c_agree = int((cache_probs.argmax(axis=1) == saved_pred).sum())
            c_diff = np.abs(cache_probs - saved_probs)
            c_f1 = f1_score(labels, cache_probs.argmax(axis=1), average="macro")
            print(f"  cached short{short_side} : agree {c_agree}/{n} ({c_agree / n:.2%}), "
                  f"max |diff| {c_diff.max():.6f}, mean |diff| {c_diff.mean():.6f}, "
                  f"macro F1 {c_f1:.4f}")
    return saved["file"].tolist(), live_probs


def _pick_one(df, mask, used_files, used_groups, rng):
    base = mask & (~df["file"].isin(used_files))
    preferred = df.loc[base & (~df["group_id"].isin(used_groups))]
    pool = preferred if not preferred.empty else df.loc[base]
    if pool.empty:
        raise ValueError("No eligible image left for a prediction screen cell.")
    pool = pool.sort_values("file")
    row = pool.iloc[int(rng.integers(len(pool)))]
    used_files.add(row["file"])
    used_groups.add(row["group_id"])
    return row["file"]


def _render_grid(cells, row_labels, nrows, ncols, suptitle, caption, out_paths, figsize):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_2d(axes)
    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r, c]
            cell = cells[r][c]
            img_rgb = cv2.cvtColor(imread(RAW_DIR / cell["file"]), cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            true_name = CLASS_NAMES[cell["label"]]
            pred_id = int(cell["prob"].argmax())
            pred_name = CLASS_NAMES[pred_id]
            ok = pred_id == cell["label"]
            tag = f"  [{cell['tag']}]" if cell.get("tag") else ""
            p = cell["prob"]
            line1 = f"True: {true_name} | Pred: {pred_name}{tag}"
            line2 = f"N {p[0]:.2f}   S {p[1]:.2f}   F {p[2]:.2f}"
            ax.set_title(f"{line1}\n{line2}", fontsize=8.0, color=OK_COLOR if ok else ERR_COLOR, pad=4)
            ax.text(0.015, 0.03, Path(cell["file"]).stem, transform=ax.transAxes,
                    fontsize=6.5, color="white",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.5, edgecolor="none"))
        axes[r, 0].set_ylabel(row_labels[r], fontsize=9.5, fontweight="bold", color=INK, labelpad=8)
    fig.suptitle(suptitle, x=0.5, y=0.99, fontsize=11, fontweight="bold", color=INK)
    fig.text(0.5, 0.005, caption, ha="center", va="bottom", fontsize=7.4, color=INK_2)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
        print(f"  saved {path.relative_to(ROOT)}")
    plt.close(fig)


def make_screens(model, device, size, short_side, seed=42, batch_size=64, cached_live=None,
                 jpeg_q95=True):
    """Build full (3x3) and AoF-only (3x2) v2 test prediction screens from live inference."""
    manifest = pd.read_csv(META_DIR / "manifest.csv")[["file", "source", "label", "group_id", "split_grouped"]]
    phash = pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]]
    hard = pd.read_csv(META_DIR / "hard_negatives.csv")
    test_df = (manifest[manifest["split_grouped"] == "test"][["file", "source", "label", "group_id"]]
               .sort_values("file")
               .reset_index(drop=True))

    if cached_live is not None:
        live_files, live_probs = cached_live
        prob_map = dict(zip(live_files, live_probs))
        probs = np.stack([prob_map[f] for f in test_df["file"]])
    else:
        probs = predict_paths([RAW_DIR / f for f in test_df["file"]], model, device, size, short_side,
                              batch_size=batch_size, jpeg_q95=jpeg_q95)
        prob_map = dict(zip(test_df["file"], probs))

    for k, col in enumerate(PROB_COLS):
        test_df[col] = probs[:, k]
    df = (test_df.merge(phash, on="file")
                 .merge(hard, on="file", how="left")
                 .fillna({"cloud": 0, "fog": 0, "sunset": 0}))
    df["pred"] = df[PROB_COLS].to_numpy().argmax(axis=1)
    df["ok"] = df["pred"] == df["label"]

    rng_full = np.random.default_rng(seed)
    used_full, groups_full = set(), set()
    full_spec = [
        [
            {"file": _pick_one(df, (df["label"] == 0) & df["ok"], used_full, groups_full, rng_full), "label": 0},
            {"file": _pick_one(df, (df["label"] == 1) & df["ok"], used_full, groups_full, rng_full), "label": 1},
            {"file": _pick_one(df, (df["label"] == 2) & df["ok"], used_full, groups_full, rng_full), "label": 2},
        ],
        [
            {"file": _pick_one(df, (df["label"] == 0) & (~df["ok"]), used_full, groups_full, rng_full), "label": 0},
            {"file": _pick_one(df, (df["label"] == 1) & (~df["ok"]), used_full, groups_full, rng_full), "label": 1},
            {"file": _pick_one(df, (df["label"] == 2) & (~df["ok"]), used_full, groups_full, rng_full), "label": 2},
        ],
        [
            {"file": _pick_one(df, (df["label"] == 0) & (df["fog"] == 1) & (df["cloud"] == 0) & (df["sunset"] == 0),
                               used_full, groups_full, rng_full), "label": 0, "tag": "fog"},
            {"file": _pick_one(df, (df["label"] == 2) & (df["gray_mean"] < 40),
                               used_full, groups_full, rng_full), "label": 2, "tag": "night fire"},
            {"file": _pick_one(df, (df["label"] == 0) & (df["sunset"] == 1) & (df["cloud"] == 0) & (df["fog"] == 0),
                               used_full, groups_full, rng_full), "label": 0, "tag": "sunset"},
        ],
    ]

    aof = df[df["source"] == "AoF"]
    n_aof_fire_err = int(((aof["label"] == 2) & (~aof["ok"])).sum())
    rng_aof = np.random.default_rng(seed)
    used_aof, groups_aof = set(), set()
    aof_wrong_row = [
        {"file": _pick_one(aof, (aof["label"] == 0) & (~aof["ok"]), used_aof, groups_aof, rng_aof), "label": 0},
        {"file": _pick_one(aof, (aof["label"] == 1) & (~aof["ok"]), used_aof, groups_aof, rng_aof), "label": 1},
    ]
    if n_aof_fire_err > 0:
        aof_wrong_row.append(
            {"file": _pick_one(aof, (aof["label"] == 2) & (~aof["ok"]), used_aof, groups_aof, rng_aof), "label": 2}
        )
        aof_err_note = "row 2: normal, smoke and fire errors"
    else:
        aof_wrong_row.insert(
            1,
            {"file": _pick_one(aof, (aof["label"] == 0) & (~aof["ok"]), used_aof, groups_aof, rng_aof), "label": 0}
        )
        aof_err_note = "row 2: two normal errors and one smoke error; AoF has 0 fire errors in v2 test"

    aof_spec = [
        [
            {"file": _pick_one(aof, (aof["label"] == 0) & aof["ok"], used_aof, groups_aof, rng_aof), "label": 0},
            {"file": _pick_one(aof, (aof["label"] == 1) & aof["ok"], used_aof, groups_aof, rng_aof), "label": 1},
            {"file": _pick_one(aof, (aof["label"] == 2) & aof["ok"], used_aof, groups_aof, rng_aof), "label": 2},
        ],
        aof_wrong_row,
    ]

    for grid in (full_spec, aof_spec):
        for row in grid:
            for cell in row:
                cell["prob"] = prob_map[cell["file"]]

    print("Generating prediction screens:")
    _render_grid(
        full_spec,
        row_labels=["Correct", "Wrong", "Hard scenes"],
        nrows=3, ncols=3,
        suptitle="MobileNetV3-Large Predictions on v2 Test Set (seed 42)",
        caption=(
            f"Selection rule: fixed-seed random sample (seed {seed}), one image per group, "
            "from live predict.py outputs on v2 test; row 1 correct, row 2 wrong, "
            "row 3 hard scenes (fog-only, night fire, sunset-only)."
        ),
        out_paths=[ROOT / "outputs" / "presentation" / "predictions_examples.png"],
        figsize=(10.2, 8.1),
    )
    _render_grid(
        aof_spec,
        row_labels=["Correct", "Wrong"],
        nrows=2, ncols=3,
        suptitle="MobileNetV3-Large Predictions on v2 Test Set — AoF Cameras Only (seed 42)",
        caption=(
            f"Selection rule: fixed-seed random sample (seed {seed}), one image per group, "
            f"from live predict.py outputs on AoF v2 test images ({aof_err_note})."
        ),
        out_paths=[
            ROOT / "outputs" / "figures" / "fig_predictions.png",
            ROOT / "outputs" / "figures" / "fig_predictions.pdf",
        ],
        figsize=(10.2, 5.5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", help="image file or folder of images")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="path to .pt model checkpoint")
    parser.add_argument("--arch", choices=list(ARCHS), default=None,
                        help="architecture (default: inferred from weights filename)")
    parser.add_argument("--size", type=int, default=None,
                        help="network input size (default: 384 if '_384' in filename, else 224)")
    parser.add_argument("--short-side", type=int, default=None,
                        help="pre-resize short side matching cache_images.py (default: 432 for 384, else 256)")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="optional directory to save images annotated with predictions")
    parser.add_argument("--csv", type=Path, default=None,
                        help="optional CSV path for prediction output")
    parser.add_argument("--no-jpeg", action="store_true",
                        help="skip the in-memory JPEG q95 round-trip used during training cache")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for --make-screens sampling")
    parser.add_argument("--check-consistency", action="store_true",
                        help="run inference on raw v2 test images and compare to saved probabilities")
    parser.add_argument("--make-screens", action="store_true",
                        help="generate full (3x3) and AoF-only (3x2) prediction screen figures")
    args = parser.parse_args()

    if args.input is None and not args.check_consistency and not args.make_screens:
        parser.error("Provide an input image/folder, or pass --check-consistency / --make-screens.")

    arch = args.arch or infer_arch(args.weights)
    size = args.size or infer_size(args.weights)
    short_side = args.short_side or default_short_side(size)
    jpeg_q95 = not args.no_jpeg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, arch, device)

    if args.input is not None:
        paths = collect_inputs(args.input)
        probs = predict_paths(paths, model, device, size, short_side,
                              batch_size=args.batch, jpeg_q95=jpeg_q95)
        rows = []
        width = max(len(p.name) for p in paths)
        print(f"{'file':<{width}}  {'pred':<6}  {'p_normal':>8}  {'p_smoke':>8}  {'p_fire':>8}")
        for p, prob in zip(paths, probs):
            pred_name = CLASS_NAMES[int(prob.argmax())]
            print(f"{p.name:<{width}}  {pred_name:<6}  {prob[0]:>8.4f}  {prob[1]:>8.4f}  {prob[2]:>8.4f}")
            rows.append({
                "file": str(p),
                "pred": pred_name,
                "p_normal": round(float(prob[0]), 5),
                "p_smoke": round(float(prob[1]), 5),
                "p_fire": round(float(prob[2]), 5),
            })
            if args.save_dir is not None:
                save_annotated(p, prob, args.save_dir / p.name)
        if args.save_dir is not None:
            print(f"Saved {len(paths)} annotated image(s) to {args.save_dir}")
        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.csv, index=False)
            print(f"Saved predictions CSV to {args.csv}")

    cached_live = None
    if args.check_consistency:
        cached_live = check_consistency(args.weights, model, device, size, short_side,
                                        args.batch, jpeg_q95=jpeg_q95)

    if args.make_screens:
        make_screens(model, device, size, short_side, seed=args.seed, batch_size=args.batch,
                     cached_live=cached_live, jpeg_q95=jpeg_q95)


if __name__ == "__main__":
    main()
