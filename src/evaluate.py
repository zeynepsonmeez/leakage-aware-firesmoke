"""Evaluate every model on every split with the same rules.

Reads the saved probabilities in outputs/preds/<model>/<split>_{val,test}.csv and writes:

  results_main.csv           accuracy, macro F1 (95% bootstrap CI) and per-class recall on test
  results_leaked_clean.csv   models trained on the official/random split, scored separately on test
                             images that do / do not have a training near-duplicate (non-dark only)
  results_by_size.csv        recall of fire and smoke on the group-aware test set by object size
  results_false_alarms.csv   false alarm rate on hard negatives, other normals and dark normals,
                             at the threshold where 90% of validation fire/smoke images raise an alarm

and the matching figures in outputs/figures/.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from common import CLASS_NAMES, META_DIR, ROOT
from group_images import hamming
from metrics import INK, INK_2, PROB_COLS, SPLIT_NAMES, plot_confusions

MODELS = {"hsv_rf": "HSV + Random Forest", "mnv3_small": "MobileNetV3-Small", "mnv3_large": "MobileNetV3-Large",
          "mnv3_large_384": "MobileNetV3-Large 384"}  # 384 x 384 input, group-aware split only
MODEL_COLORS = {"hsv_rf": "#9b9a94", "mnv3_small": "#7aa7e0", "mnv3_large": "#1f5fae", "mnv3_large_384": "#0b2f5e"}
SPLITS = ["split_official", "split_random", "split_grouped"]
SPLIT_COLORS = {"split_official": "#2a78d6", "split_random": "#eb6834", "split_grouped": "#1baf7a"}
GRID = "#e4e3df"
SIZE_BINS = [(0, 8, "< 8 px"), (8, 16, "8-16 px"), (16, np.inf, "> 16 px")]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def macro_f1(y, p):
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))


def bootstrap_ci(y, p, stat, n_boot, rng):
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    values = np.array([stat(y[i], p[i]) for i in idx])
    return np.percentile(values, [2.5, 97.5])


def group_bootstrap_ci(y, p, groups, stat, n_boot, rng):
    """Cluster bootstrap: resample near-duplicate groups with replacement and keep all their images.

    Images of one group are not independent, so resampling single images gives too narrow intervals.
    """
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    values = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[g] for g in picked])
        values.append(stat(y[idx], p[idx]))
    return np.percentile(values, [2.5, 97.5])


def load(model, split, subset):
    path = ROOT / "outputs" / "preds" / model / f"{split}_{subset}.csv"
    return pd.read_csv(path) if path.exists() else None


def nearest_train_distance(manifest, split, hashes):
    train = hashes[(manifest[split] == "train").to_numpy()]
    test_mask = (manifest[split] == "test").to_numpy()
    te = hashes[test_mask]
    d = np.concatenate([hamming(te[i:i + 256], train).min(1) for i in range(0, len(te), 256)])
    return pd.Series(d, index=manifest.loc[test_mask, "file"].to_numpy())


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "outputs" / "figures" / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  saved {name}")


def main_results(n_boot, rng, group_of, group_rng):
    rows = []
    for model in MODELS:
        for split in SPLITS:
            pr = load(model, split, "test")
            if pr is None:
                continue
            y, p = pr["label"].to_numpy(), pr[PROB_COLS].to_numpy().argmax(1)
            lo, hi = bootstrap_ci(y, p, macro_f1, n_boot, rng)
            glo, ghi = group_bootstrap_ci(y, p, pr["file"].map(group_of).to_numpy(), macro_f1, n_boot, group_rng)
            row = {"model": model, "split": split, "n": len(y), "n_groups": pr["file"].map(group_of).nunique(),
                   "accuracy": round((y == p).mean(), 4), "macro_f1": round(macro_f1(y, p), 4),
                   "macro_f1_lo": round(lo, 4), "macro_f1_hi": round(hi, 4),
                   "macro_f1_group_lo": round(glo, 4), "macro_f1_group_hi": round(ghi, 4)}
            for k in sorted(CLASS_NAMES):
                row[f"recall_{CLASS_NAMES[k]}"] = round((p[y == k] == k).mean(), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def plot_main(res):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    models = [m for m in MODELS if m in set(res["model"])]
    offsets = {s: o for s, o in zip(SPLITS, (-0.22, 0.0, 0.22))}
    for split in SPLITS:
        part = res[res["split"] == split].set_index("model").reindex(models)
        y = np.arange(len(models)) + offsets[split]
        lo, hi = part["macro_f1_group_lo"], part["macro_f1_group_hi"]  # the more conservative group-level CI
        ax.errorbar(part["macro_f1"], y, xerr=[part["macro_f1"] - lo, hi - part["macro_f1"]],
                    fmt="o", color=SPLIT_COLORS[split], ms=6, capsize=0, elinewidth=2, label=SPLIT_NAMES[split])
        for xv, hi, yv in zip(part["macro_f1"], hi, y):
            ax.text(hi + 0.003, yv, f"{xv:.3f}", va="center", fontsize=7, color=INK_2)  # right of the CI line
    ax.set_yticks(range(len(models)), [MODELS[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("Test macro F1 (95% CI, bootstrap over near-duplicate groups)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Same models, three splits: scores drop on the group-aware split", loc="left")
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
    save(fig, "fig_results_main")


def leaked_clean(manifest, hashes, dark, n_boot, rng, threshold=10):
    rows = []
    for split in ["split_official", "split_random"]:
        dist = nearest_train_distance(manifest, split, hashes)
        for model in MODELS:
            pr = load(model, split, "test")
            if pr is None:
                continue
            pr = pr[~pr["file"].map(dark)]
            leaked = pr["file"].map(dist).to_numpy() <= threshold
            for name, mask in (("leaked", leaked), ("clean", ~leaked)):
                y, p = pr.loc[mask, "label"].to_numpy(), pr.loc[mask, PROB_COLS].to_numpy().argmax(1)
                lo, hi = bootstrap_ci(y, p, macro_f1, n_boot, rng)
                rows.append({"model": model, "split": split, "subset": name, "n": int(mask.sum()),
                             "macro_f1": round(macro_f1(y, p), 4), "macro_f1_lo": round(lo, 4), "macro_f1_hi": round(hi, 4)})
    return pd.DataFrame(rows)


def plot_leaked_clean(lc, res):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    models = [m for m in MODELS if m in set(lc["model"])]
    part = lc[lc["split"] == "split_random"].set_index(["model", "subset"])
    grouped = res[res["split"] == "split_grouped"].set_index("model")
    for i, m in enumerate(models):
        a, b = part.loc[(m, "leaked"), "macro_f1"], part.loc[(m, "clean"), "macro_f1"]
        ax.plot([b, a], [i, i], color=GRID, linewidth=3, zorder=1)
        ax.scatter(a, i, s=60, color=SPLIT_COLORS["split_random"], zorder=3,
                   label="Random-split test, leaked images" if i == 0 else None)
        ax.scatter(b, i, s=60, facecolor="white", edgecolor=SPLIT_COLORS["split_random"], linewidth=2, zorder=3,
                   label="Random-split test, clean images" if i == 0 else None)
        if m in grouped.index:
            ax.scatter(grouped.loc[m, "macro_f1"], i, s=60, marker="D", color=SPLIT_COLORS["split_grouped"], zorder=3,
                       label="Group-aware split (separate model)" if i == 0 else None)
        ax.text(a + 0.006, i - 0.25, f"{a:.3f}", fontsize=7, color=INK_2)
        ax.text(b - 0.006, i - 0.25, f"{b:.3f}", fontsize=7, color=INK_2, ha="right")
    ax.set_yticks(range(len(models)), [MODELS[m] for m in models])
    ax.set_ylim(len(models) - 0.5, -0.9)
    ax.set_xlabel("Test macro F1 (non-dark images)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Same model, same test set: leaked images are much easier", loc="left")
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2)
    save(fig, "fig_leaked_vs_clean")


def paired_difference(model_a, model_b, group_of, n_boot, rng, split="split_grouped"):
    """Macro F1 of model_b minus model_a on the same test images, with a paired cluster-bootstrap CI."""
    a, b = load(model_a, split, "test"), load(model_b, split, "test")
    if a is None or b is None:
        return None
    b = b.set_index("file").loc[a["file"]].reset_index()
    y = a["label"].to_numpy()
    pa, pb = a[PROB_COLS].to_numpy().argmax(1), b[PROB_COLS].to_numpy().argmax(1)
    _, inverse = np.unique(a["file"].map(group_of).to_numpy(), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), size=len(members))])
        diffs.append(macro_f1(y[idx], pb[idx]) - macro_f1(y[idx], pa[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"model_a": model_a, "model_b": model_b, "split": split,
            "macro_f1_a": round(macro_f1(y, pa), 4), "macro_f1_b": round(macro_f1(y, pb), 4),
            "difference": round(macro_f1(y, pb) - macro_f1(y, pa), 4), "diff_lo": round(lo, 4), "diff_hi": round(hi, 4),
            "share_boot_le_0": round((diffs <= 0).mean(), 4)}


def recall_by_size(manifest, input_size=224):
    side = manifest.set_index("file")["label_box_side"] * input_size
    rows = []
    for model in MODELS:
        pr = load(model, "split_grouped", "test")
        if pr is None:
            continue
        pr = pr[pr["label"] > 0].assign(side=lambda d: d["file"].map(side))
        pred = pr[PROB_COLS].to_numpy().argmax(1)
        for label in (2, 1):
            for lo, hi, name in SIZE_BINS:
                mask = (pr["label"].to_numpy() == label) & (pr["side"] >= lo).to_numpy() & (pr["side"] < hi).to_numpy()
                rows.append({"model": model, "class": CLASS_NAMES[label], "size_bin": name, "n": int(mask.sum()),
                             "recall": round((pred[mask] == label).mean(), 4) if mask.any() else np.nan,
                             "detected_as_any_alarm": round((pred[mask] > 0).mean(), 4) if mask.any() else np.nan})
    return pd.DataFrame(rows)


def plot_by_size(bs):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    models = [m for m in MODELS if m in set(bs["model"])]
    width = 0.8 / len(models)
    for ax, cls in zip(axes, ["fire", "smoke"]):
        part = bs[bs["class"] == cls]
        for j, m in enumerate(models):
            v = part[part["model"] == m].set_index("size_bin").reindex([b[2] for b in SIZE_BINS])
            x = np.arange(len(SIZE_BINS)) + (j - (len(models) - 1) / 2) * width
            ax.bar(x, v["recall"], width=width * 0.92, color=MODEL_COLORS[m], label=MODELS[m])
        ns = part[part["model"] == models[0]].set_index("size_bin").reindex([b[2] for b in SIZE_BINS])["n"]
        ax.set_xticks(range(len(SIZE_BINS)), [f"{b[2]}\n(n={n})" for b, n in zip(SIZE_BINS, ns)], fontsize=8)
        ax.set_title(f"{cls.capitalize()} recall by largest-box size", loc="left")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Recall (group-aware test)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles, labels, fontsize=7.5, loc="upper left", ncol=len(models), bbox_to_anchor=(0.06, 1.0))
    save(fig, "fig_recall_by_size")


def false_alarms(manifest, dark, target_recall=0.90):
    hard = pd.read_csv(META_DIR / "hard_negatives.csv").set_index("file")
    rows = []
    for model in MODELS:
        val, test = load(model, "split_grouped", "val"), load(model, "split_grouped", "test")
        if val is None or test is None:
            continue
        # Alarm score = 1 - p(normal); threshold so that target_recall of validation fire/smoke images alarm
        val_pos = 1 - val.loc[val["label"] > 0, "p_normal"].to_numpy()
        thr = np.quantile(val_pos, 1 - target_recall)
        score = 1 - test["p_normal"].to_numpy()
        alarm = score >= thr
        argmax = test[PROB_COLS].to_numpy().argmax(1)
        normal = (test["label"] == 0).to_numpy()
        is_hard = test["file"].isin(hard.index).to_numpy()
        is_dark = test["file"].map(dark).to_numpy()
        subsets = {"positives (fire+smoke)": ~normal, "all normals": normal, "hard negatives": normal & is_hard,
                   "other normals": normal & ~is_hard, "dark normals": normal & is_dark, "non-dark normals": normal & ~is_dark}
        for cat in ("cloud", "fog", "sunset"):
            subsets[f"hard: {cat}"] = normal & test["file"].map(hard[cat]).fillna(0).astype(bool).to_numpy()
        for name, mask in subsets.items():
            rows.append({"model": model, "subset": name, "n": int(mask.sum()), "threshold": round(thr, 4),
                         "alarm_rate": round(alarm[mask].mean(), 4),
                         "argmax_fire_rate": round((argmax[mask] == 2).mean(), 4),
                         "argmax_smoke_rate": round((argmax[mask] == 1).mean(), 4)})
    return pd.DataFrame(rows)


def plot_false_alarms(fa):
    order = ["other normals", "hard negatives", "hard: cloud", "hard: fog", "hard: sunset", "dark normals"]
    models = [m for m in MODELS if m in set(fa["model"])]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        v = fa[fa["model"] == m].set_index("subset").reindex(order)
        x = np.arange(len(order)) + (j - (len(models) - 1) / 2) * width
        ax.bar(x, v["alarm_rate"], width=width * 0.92, color=MODEL_COLORS[m], label=MODELS[m])
    ns = fa[fa["model"] == models[0]].set_index("subset").reindex(order)["n"]
    ax.set_xticks(range(len(order)), [f"{o}\n(n={n})" for o, n in zip(order, ns)], fontsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("False alarm rate")
    ax.grid(axis="x", visible=False)
    ax.set_title("False alarms on normal images at 90% fire/smoke recall (group-aware test)", loc="left", pad=22)
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models))
    save(fig, "fig_false_alarms")


def plot_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, arch in zip(axes, ["small", "large"]):
        for split in SPLITS:
            path = ROOT / "outputs" / "logs" / f"mnv3_{arch}_{split}.csv"
            if path.exists():
                h = pd.read_csv(path)
                ax.plot(h["epoch"], h["val_macro_f1"], color=SPLIT_COLORS[split], linewidth=2, label=SPLIT_NAMES[split])
                best = h["val_macro_f1"].idxmax()
                ax.scatter(h.loc[best, "epoch"], h.loc[best, "val_macro_f1"], s=30, color=SPLIT_COLORS[split], zorder=3)
        ax.set_title(f"MobileNetV3-{arch.capitalize()}", loc="left")
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Validation macro F1")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_training_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--dark-threshold", type=float, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    tables = ROOT / "outputs" / "tables"
    (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(META_DIR / "manifest.csv").merge(pd.read_csv(META_DIR / "phash.csv"), on="file")
    hashes = np.array([int(h, 16) for h in manifest["phash"]], dtype=np.uint64)
    dark = manifest.set_index("file")["gray_mean"] < args.dark_threshold

    pd.set_option("display.width", 200)
    group_of = manifest.set_index("file")["group_id"]
    # separate generator, so the image-level intervals stay identical to earlier runs
    res = main_results(args.n_boot, rng, group_of, np.random.default_rng(args.seed + 1))
    res.to_csv(tables / "results_main.csv", index=False)
    print("Main results (test):\n" + res.to_string(index=False))
    lc = leaked_clean(manifest, hashes, dark, args.n_boot, rng)
    lc.to_csv(tables / "results_leaked_clean.csv", index=False)
    print("\nLeaked vs clean test images:\n" + lc.to_string(index=False))
    # Paired comparisons on the group-aware test set; own generator so other results stay unchanged
    pair_rng = np.random.default_rng(args.seed + 2)
    pairs = [paired_difference(a, b, group_of, args.n_boot, pair_rng)
             for a, b in (("mnv3_small", "mnv3_large"), ("hsv_rf", "mnv3_small"), ("mnv3_large", "mnv3_large_384"))]
    pairs = pd.DataFrame([p for p in pairs if p])
    pairs.to_csv(tables / "results_paired.csv", index=False)
    print("\nPaired differences (group-aware test, cluster bootstrap):\n" + pairs.to_string(index=False))
    bs = recall_by_size(manifest)
    bs.to_csv(tables / "results_by_size.csv", index=False)
    print("\nRecall by object size (group-aware test):\n" + bs.to_string(index=False))
    fa = false_alarms(manifest, dark)
    fa.to_csv(tables / "results_false_alarms.csv", index=False)
    print("\nFalse alarms (group-aware test):\n" + fa.to_string(index=False))

    print("\nFigures:")
    plot_main(res)
    plot_leaked_clean(lc, res)
    plot_by_size(bs)
    plot_false_alarms(fa)
    plot_training_curves()
    for model in MODELS:
        preds = {s: load(model, s, "test") for s in SPLITS}
        preds = {s: p for s, p in preds.items() if p is not None}
        if preds:
            plot_confusions(preds, f"{MODELS[model]}: test confusion matrices (row-normalized)",
                            ROOT / "outputs" / "figures" / f"fig_confusion_{model}")
            print(f"  saved fig_confusion_{model}")


if __name__ == "__main__":
    main()
