"""Exploratory data analysis of the cleaned D-Fire data.

Figures (PNG + PDF) go to outputs/figures/, summary tables to outputs/tables/.

  fig_class_by_source    class composition per source (stacked bars)
  fig_brightness         distribution of mean gray level per class, with the dark-image threshold
  fig_hsv_profiles       mean H, S and V histograms per class
  fig_group_sizes        how many images sit in groups of each size
  fig_leakage_curve      share of test images with a near-duplicate in train, per split
  fig_box_sizes          short side of the largest fire / smoke box at 224 x 224
  fig_examples           example images per class (AoF images only)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from tqdm import tqdm

from common import META_DIR, RAW_DIR, ROOT, imread
from group_images import hamming

# Reference categorical palette, slots 1-3 in fixed order; one color per class in every figure.
CLASS_ORDER = ["normal", "fire", "smoke"]
CLASS_COLORS = {"normal": "#2a78d6", "fire": "#eb6834", "smoke": "#1baf7a"}
SPLIT_ORDER = ["split_official", "split_random", "split_grouped_v1", "split_grouped"]
SPLIT_NAMES = {"split_official": "Official D-Fire split", "split_random": "Random split",
               "split_grouped_v1": "Group-aware v1 (pHash only)", "split_grouped": "Group-aware v2 (calibrated + purge)"}
SPLIT_COLORS = {"split_official": "#2a78d6", "split_random": "#eb6834", "split_grouped_v1": "#9a9890",
                "split_grouped": "#1baf7a"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LABEL_NAMES = {0: "normal", 1: "smoke", 2: "fire"}
H_BINS, S_BINS, V_BINS = 36, 32, 32

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name, out):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  saved {name}")


def class_by_source(df, out, tables):
    counts = pd.crosstab(df["source"], df["class"]).reindex(columns=CLASS_ORDER)
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    shares = counts.div(counts.sum(axis=1), axis=0)
    table = counts.copy()
    table["total"] = counts.sum(axis=1)
    for c in CLASS_ORDER:
        table[f"{c}_share"] = shares[c].round(4)
    table.to_csv(tables / "eda_class_by_source.csv")

    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    left = np.zeros(len(counts))
    for c in CLASS_ORDER:
        ax.barh(counts.index, counts[c], left=left, color=CLASS_COLORS[c], height=0.6,
                edgecolor="white", linewidth=1.5, label=c)
        for i, (n, s) in enumerate(zip(counts[c], shares[c])):
            if n > 0.06 * counts.to_numpy().sum(axis=1).max():   # only label segments wide enough to fit
                ax.text(left[i] + n / 2, i, f"{s:.0%}", ha="center", va="center", color="white", fontsize=8)
        left += counts[c].to_numpy()
    for i, total in enumerate(counts.sum(axis=1)):
        ax.text(total + 120, i, f"{total:,}", va="center", color=INK_2, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Images")
    ax.grid(axis="y", visible=False)
    ax.set_title("Class composition by source", loc="left")
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), fontsize=8)
    save(fig, "fig_class_by_source", out)


def resolution_table(df, tables):
    df = df.assign(short_side=df[["width", "height"]].min(axis=1))
    t = df.groupby("source").agg(
        n=("file", "size"), width_median=("width", "median"), height_median=("height", "median"),
        short_side_min=("short_side", "min"), short_side_median=("short_side", "median"),
        share_short_side_below_224=("short_side", lambda s: round((s < 224).mean(), 4)))
    t.to_csv(tables / "eda_resolution.csv")
    print(t.to_string())


def brightness(df, out, dark_threshold):
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    bins = np.linspace(0, 255, 52)
    for c in CLASS_ORDER:
        v = df.loc[df["class"] == c, "gray_mean"]
        ax.hist(v, bins=bins, histtype="step", linewidth=2, color=CLASS_COLORS[c],
                weights=np.full(len(v), 1 / len(v)), label=f"{c} ({(v < dark_threshold).mean():.0%} dark)")
    ax.axvline(dark_threshold, color=INK_2, linewidth=1, linestyle="--")
    ax.text(dark_threshold + 3, ax.get_ylim()[1] * 0.92, f"dark threshold = {dark_threshold:g}",
            color=INK_2, fontsize=8)
    ax.set_xlabel("Mean gray level (64x64 thumbnail)")
    ax.set_ylabel("Share of class images")
    ax.set_title("Image brightness by class", loc="left")
    ax.legend(fontsize=8)
    save(fig, "fig_brightness", out)


def hsv_histograms(files, raw, workers):
    def hist(f):
        img = cv2.resize(imread(raw / f), (128, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = np.bincount((hsv[..., 0].ravel().astype(int) * H_BINS) // 180, minlength=H_BINS)
        s = np.bincount((hsv[..., 1].ravel().astype(int) * S_BINS) // 256, minlength=S_BINS)
        v = np.bincount((hsv[..., 2].ravel().astype(int) * V_BINS) // 256, minlength=V_BINS)
        n = hsv.shape[0] * hsv.shape[1]
        return np.concatenate([h, s, v]) / n
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(tqdm(pool.map(hist, files), total=len(files), desc="HSV")))


def hsv_profiles(df, hists, out, tables):
    parts = {"Hue (H)": (slice(0, H_BINS), np.arange(H_BINS) * 360 / H_BINS + 5, "Hue (degrees)"),
             "Saturation (S)": (slice(H_BINS, H_BINS + S_BINS), (np.arange(S_BINS) + 0.5) / S_BINS, "Saturation"),
             "Value (V)": (slice(H_BINS + S_BINS, None), (np.arange(V_BINS) + 0.5) / V_BINS, "Value")}
    means = {c: hists[(df["class"] == c).to_numpy()].mean(0) for c in CLASS_ORDER}
    pd.DataFrame(means).to_csv(tables / "eda_hsv_mean_histograms.csv", index_label="bin")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (title, (sl, x, xlabel)) in zip(axes, parts.items()):
        for c in CLASS_ORDER:
            ax.plot(x, means[c][sl], color=CLASS_COLORS[c], linewidth=2, label=c)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Mean share of pixels")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig_hsv_profiles", out)


def group_sizes(df, out, tables):
    sizes = df.groupby("group_id").size()
    edges = [1, 2, 6, 11, 51, 101, 501, np.inf]
    labels = ["1", "2-5", "6-10", "11-50", "51-100", "101-500", ">500"]
    binned = pd.cut(sizes, edges, right=False, labels=labels)
    t = pd.DataFrame({"groups": binned.value_counts().reindex(labels),
                      "images": sizes.groupby(binned, observed=False).sum().reindex(labels)})
    t["image_share"] = (t["images"] / t["images"].sum()).round(4)
    t.to_csv(tables / "eda_group_sizes.csv", index_label="group_size")

    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    ax.bar(labels, t["images"], color="#2a78d6", width=0.7)
    for i, (n_img, n_grp) in enumerate(zip(t["images"], t["groups"])):
        ax.text(i, n_img + 150, f"{n_img:,} img\n{n_grp:,} groups", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_ylim(0, t["images"].max() * 1.3)
    ax.set_xlabel("Group size (images per near-duplicate group)")
    ax.set_ylabel("Images")
    ax.grid(axis="x", visible=False)
    ax.set_title("Images by near-duplicate group size", loc="left")
    save(fig, "fig_group_sizes", out)


def box_sizes(df, out, tables, size=224):
    rows = []
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    bins = np.logspace(0, np.log10(size), 30)
    for c in ("fire", "smoke"):
        px = (df.loc[df["class"] == c, "label_box_side"] * size).clip(lower=1)
        ax.hist(px, bins=bins, histtype="step", linewidth=2, color=CLASS_COLORS[c],
                label=f"{c} (n={len(px):,}; {(px < 8).mean():.0%} < 8 px)")
        rows += [{"class": c, "n": len(px), "share_lt_8px": round(float((px < 8).mean()), 4),
                  "share_8_16px": round(float(((px >= 8) & (px <= 16)).mean()), 4),
                  "median_px": round(float(px.median()), 1)}]
    pd.DataFrame(rows).to_csv(tables / "eda_box_sizes.csv", index=False)
    for x in (8, 16):
        ax.axvline(x, color=INK_2, linewidth=1, linestyle="--")
        ax.text(x * 1.05, ax.get_ylim()[1] * 0.55, f"{x} px", fontsize=8, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlabel(f"Short side of the largest box at {size} x {size} (px, log scale)")
    ax.set_ylabel("Images")
    ax.set_title("Size of the largest labeled box per image", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_box_sizes", out)


def leakage_curve(df, out, tables, dark_threshold, max_t=16):
    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)
    keep = (df["gray_mean"] >= dark_threshold).to_numpy()
    rows = []
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for col in SPLIT_ORDER:
        tr = hashes[(df[col] == "train").to_numpy()]
        test_mask = ((df[col] == "test").to_numpy()) & keep
        te = hashes[test_mask]
        nearest = np.concatenate([hamming(te[i:i + 256], tr).min(1) for i in range(0, len(te), 256)])
        ts = np.arange(max_t + 1)
        share = np.array([(nearest <= t).mean() for t in ts])
        rows += [{"split": col, "t": int(t), "share": round(float(s), 4), "n_test": len(te)} for t, s in zip(ts, share)]
        ax.plot(ts, share, color=SPLIT_COLORS[col], linewidth=2, marker="o", markersize=4, label=SPLIT_NAMES[col])
    pd.DataFrame(rows).to_csv(tables / "leakage_curve.csv", index=False)
    ax.axvline(10, color=INK_2, linewidth=1, linestyle="--")
    ax.text(9.8, 0.3, "grouping\nthreshold", fontsize=8, color=INK_2, ha="right")
    ax.set_xlim(0, max_t + 0.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("pHash Hamming distance t")
    ax.set_ylabel("Test images with a train\nimage within distance t")
    ax.set_title("Near-duplicate leakage from train into test (non-dark test images)", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig_leakage_curve", out)


def examples(df, raw, out, per_class=4, seed=0):
    aof = df[(df["source"] == "AoF") & (df["gray_mean"] >= 40)]
    fig, axes = plt.subplots(3, per_class, figsize=(7.2, 3.6))
    for r, c in enumerate(CLASS_ORDER):
        picks = aof[aof["class"] == c].drop_duplicates("group_id").sample(per_class, random_state=seed)
        for k, f in enumerate(picks["file"]):
            ax = axes[r, k]
            ax.imshow(cv2.cvtColor(imread(raw / f), cv2.COLOR_BGR2RGB))
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(c, rotation=0, ha="right", va="center", color=CLASS_COLORS[c], fontsize=10)
    fig.suptitle("Example images per class (AoF cameras, one per group)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_examples", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=str, default=str(RAW_DIR))
    parser.add_argument("--meta", type=str, default=str(META_DIR))
    parser.add_argument("--dark-threshold", type=float, default=40)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw, meta = Path(args.raw), Path(args.meta)
    out, tables = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    df = (pd.read_csv(meta / "manifest.csv")
          .merge(pd.read_csv(meta / "clean.csv")[["file", "width", "height"]], on="file")
          .merge(pd.read_csv(meta / "phash.csv"), on="file"))
    df["class"] = df["label"].map(LABEL_NAMES)

    print("Resolution summary:")
    resolution_table(df, tables)
    print("Figures:")
    class_by_source(df, out, tables)
    brightness(df, out, args.dark_threshold)
    group_sizes(df, out, tables)
    box_sizes(df, out, tables)
    leakage_curve(df, out, tables, args.dark_threshold)
    examples(df, raw, out)
    hists = hsv_histograms(df["file"].tolist(), raw, args.workers)
    hsv_profiles(df, hists, out, tables)


if __name__ == "__main__":
    main()
