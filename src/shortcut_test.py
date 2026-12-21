"""Intervention test for a "dark means fire" shortcut (MobileNetV3-Large, group-aware v2, all seeds).

Grad-CAM only shows where the model looks. Here the image is changed and the prediction re-scored:

  mask flames     fire boxes (enlarged by 10%) are filled from their surroundings (cv2.inpaint);
                  a model that relies on the flames should lose its fire prediction, also at night.
                  At night the surroundings of a flame are its glow, so two stricter variants are added:
                  "dark fill" uses the median color outside the boxes, "wide" enlarges the boxes by 50%
  mask elsewhere  control: regions of the same size away from the boxes are filled the same way
  darken          bright normal images are darkened to the typical brightness of night images;
                  a "dark means fire" shortcut would raise the fire probability

Each run uses the fire test images that this seed classifies as fire. Results are seed means with 95%
intervals from a bootstrap over near-duplicate groups, for night (mean gray < 40) and day images.

Outputs: outputs/tables/shortcut_test.csv, outputs/figures/fig_shortcut_test.{png,pdf}
"""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse

import cv2
import numpy as np
import pandas as pd
import torch

from common import META_DIR, PROCESSED_DIR, ROOT, imread
from evaluate import MODEL_COLORS, seed_bootstrap_ci   # importing evaluate also sets the figure style
from gradcam import boxes
from train_mnv3 import MEAN, STD, build_model

SIZE = 224
DARK = 40
NIGHT_LEVEL = 15.0     # typical mean gray level of the dataset's night images


def load_224(file):
    img = imread(PROCESSED_DIR / "short256" / file)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)       # BGR uint8, squashed as in training


def box_mask(bxs, grow=0.10):
    m = np.zeros((SIZE, SIZE), np.uint8)
    for _, x, y, w, h in bxs:
        w, h = w * (1 + grow), h * (1 + grow)
        x0, x1 = int(max(0, (x - w / 2) * SIZE)), int(min(SIZE, np.ceil((x + w / 2) * SIZE)))
        y0, y1 = int(max(0, (y - h / 2) * SIZE)), int(min(SIZE, np.ceil((y + h / 2) * SIZE)))
        m[y0:y1, x0:x1] = 255
    return m


def elsewhere_mask(mask, rng, tries=200):
    """Same-size rectangles placed at random so that they do not touch the original mask."""
    out = np.zeros_like(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for k in range(1, n):
        x, y, w, h, _ = stats[k]
        for _ in range(tries):
            nx, ny = rng.integers(0, SIZE - w + 1), rng.integers(0, SIZE - h + 1)
            if not mask[ny:ny + h, nx:nx + w].any() and not out[ny:ny + h, nx:nx + w].any():
                out[ny:ny + h, nx:nx + w] = 255
                break
        else:
            return None                                   # boxes too large to place elsewhere
    return out


def fill(img, mask):
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)


def fill_median(img, mask):
    out = img.copy()
    out[mask > 0] = np.median(img[mask == 0], axis=0).astype(np.uint8)
    return out


def darken(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()
    return np.clip(img.astype(np.float32) * (NIGHT_LEVEL / max(gray, 1.0)), 0, 255).astype(np.uint8)


def predict(model, imgs, device, batch=64):
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            x = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs[i:i + batch]])
            x = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255
            out.append(torch.softmax(model((x - mean) / std).float(), 1).cpu().numpy())
    return np.concatenate(out)            # columns: normal, smoke, fire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)

    m = pd.read_csv(META_DIR / "manifest.csv").merge(pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]], on="file")
    test = m[m["split_grouped"] == "test"].reset_index(drop=True)
    fire = test[test["label"] == 2].reset_index(drop=True)
    day_normal = test[(test["label"] == 0) & (test["gray_mean"] >= DARK)].reset_index(drop=True)

    # Prepare the image variants once; every seed scores the same images
    orig, flames, elsewhere, flames_dark, flames_wide, keep = [], [], [], [], [], []
    for f in fire["file"]:
        img = load_224(f)
        mask = box_mask(boxes(f, {"1"}))
        other = elsewhere_mask(mask, rng)
        if not mask.any() or other is None:
            keep.append(False)
            continue
        keep.append(True)
        orig.append(img)
        flames.append(fill(img, mask))
        elsewhere.append(fill(img, other))
        flames_dark.append(fill_median(img, mask))
        flames_wide.append(fill_median(img, box_mask(boxes(f, {"1"}), grow=0.5)))
    fire = fire[np.array(keep)].reset_index(drop=True)
    normals = [load_224(f) for f in day_normal["file"]]
    darkened = [darken(im) for im in normals]
    print(f"fire images: {len(fire)} (night {int((fire['gray_mean'] < DARK).sum())}) | bright normals: {len(day_normal)}")

    per_seed = {}
    for seed in args.seeds:
        model = build_model("large")
        model.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"mnv3_large_split_grouped_seed{seed}.pt", map_location=device))
        model.to(device).eval()
        p = {name: predict(model, imgs, device) for name, imgs in
             (("orig", orig), ("flames", flames), ("elsewhere", elsewhere), ("flames_dark", flames_dark),
              ("flames_wide", flames_wide), ("normal", normals), ("darkened", darkened))}
        per_seed[seed] = p
        print(f"seed {seed} done")

    rows = []
    night = (fire["gray_mean"] < DARK).to_numpy()
    groups = fire["group_id"].to_numpy()
    for light, sel in (("night", night), ("day", ~night)):
        # images this seed calls fire before the change
        for variant in ("flames", "flames_dark", "flames_wide", "elsewhere"):
            drops, still, lo_hi = [], [], []
            vals_drop, vals_still = [], []
            for seed, p in per_seed.items():
                ok = sel & (p["orig"].argmax(1) == 2)
                vals_drop.append((p["orig"][:, 2] - p[variant][:, 2]))
                vals_still.append((p[variant].argmax(1) == 2).astype(float))
                drops.append(vals_drop[-1][ok].mean())
                still.append(vals_still[-1][ok].mean())
            ok_all = sel & np.all([p["orig"].argmax(1) == 2 for p in per_seed.values()], axis=0)
            stat = lambda _y, v: v.mean()
            lo, hi = seed_bootstrap_ci(np.zeros(ok_all.sum(), int), [v[ok_all] for v in vals_still], groups[ok_all], stat, args.n_boot, rng)
            rows.append({"test": f"mask {variant}", "images": light, "n": int(ok_all.sum()),
                         "mean_drop_p_fire": round(float(np.mean(drops)), 4),
                         "still_called_fire": round(float(np.mean(still)), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    ngroups = day_normal["group_id"].to_numpy()
    for variant in ("normal", "darkened"):
        vals = [(p[variant].argmax(1) == 2).astype(float) for p in per_seed.values()]
        lo, hi = seed_bootstrap_ci(np.zeros(len(day_normal), int), vals, ngroups, lambda _y, v: v.mean(), args.n_boot, rng)
        rows.append({"test": "darken" if variant == "darkened" else "darken (before)", "images": "day normals",
                     "n": len(day_normal), "mean_p_fire": round(float(np.mean([p[variant][:, 2].mean() for p in per_seed.values()])), 4),
                     "called_fire": round(float(np.mean([v.mean() for v in vals])), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "outputs" / "tables" / "shortcut_test.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    labels, vals, lo, hi = [], [], [], []
    for light in ("day", "night"):
        for variant in ("elsewhere", "flames_wide"):
            r = res[(res["test"] == f"mask {variant}") & (res["images"] == light)].iloc[0]
            labels.append(f"{light}\nmask {'elsewhere' if variant == 'elsewhere' else 'flames'}\n(n={r['n']})")
            vals.append(r["still_called_fire"]); lo.append(r["ci_lo"]); hi.append(r["ci_hi"])
    colors = ["#c3c2b7", MODEL_COLORS["mnv3_large"]] * 2
    ax.bar(range(4), vals, color=colors, yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], error_kw={"elinewidth": 0.8})
    ax.set_xticks(range(4), labels, fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Fire images still called fire")
    ax.set_title("Masking the labeled flames (boxes +50%, dark fill)", loc="left")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    d = res[res["images"] == "day normals"].set_index("test")
    v = [d.loc["darken (before)", "called_fire"], d.loc["darken", "called_fire"]]
    ax.bar([0, 1], v, color=["#c3c2b7", MODEL_COLORS["mnv3_large"]],
           yerr=[[v[0] - d.loc["darken (before)", "ci_lo"], v[1] - d.loc["darken", "ci_lo"]],
                 [d.loc["darken (before)", "ci_hi"] - v[0], d.loc["darken", "ci_hi"] - v[1]]], error_kw={"elinewidth": 0.8})
    ax.set_xticks([0, 1], ["day normal\nas is", "day normal\ndarkened"], fontsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Called fire")
    ax.set_title("Darkness alone", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "outputs" / "figures" / f"fig_shortcut_test.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved fig_shortcut_test")


if __name__ == "__main__":
    main()
