"""Evaluate every model on every split with the same rules (version 2: several seeds).

Reads the saved probabilities in outputs/preds/<model>/seed<seed>/<split>_{val,test}.csv. Every score
is averaged over the available seeds, and every 95% confidence interval comes from a bootstrap over
near-duplicate groups (metadata/manifest.csv, group_id) in which each resample scores all seeds.

  results_main.csv           macro F1 per seed, mean, SD and CI; per-class recall (seed mean)
  results_per_class.csv      precision, recall and F1 per class plus macro averages (seed mean and SD)
  results_pr_auc.csv         one-vs-rest PR-AUC (average precision) per class and macro (seed mean and SD)
  results_paired.csv         paired differences between models on the group-aware test set
  results_leaked_clean.csv   official/random-split models on test images with / without a training
                             near-duplicate under the calibrated rule (group_images.PURGE_RULE), for all
                             images and for WEB images only (same source, so no source mix-up)
  results_by_size.csv        fire and smoke recall on the group-aware test set by largest-box size
  results_false_alarms.csv   alarm rate on normal test images by hard-negative category (mutually
                             exclusive), dark normals and other normals; the threshold is set per seed on
                             validation for 90% fire/smoke recall and the achieved val/test recall is reported
  results_false_alarms_fire90.csv  same subsets using a p(fire) threshold set on validation for 90% fire recall

and the matching figures in outputs/figures/.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import CLASS_NAMES, META_DIR, ROOT
from metrics import INK, INK_2, PROB_COLS, plot_confusions

MODELS = {"hsv_rf": "HSV + Random Forest", "mnv3_small": "MobileNetV3-Small", "mnv3_large": "MobileNetV3-Large",
          "mnv3_large_384": "MobileNetV3-Large 384"}
MODEL_COLORS = {"hsv_rf": "#9b9a94", "mnv3_small": "#7aa7e0", "mnv3_large": "#1f5fae", "mnv3_large_384": "#0b2f5e"}
SPLITS = ["split_official", "split_random", "split_grouped_v1", "split_grouped"]
SPLIT_NAMES = {"split_official": "Official split", "split_random": "Random split",
               "split_grouped_v1": "Group-aware v1", "split_grouped": "Group-aware v2"}
SPLIT_COLORS = {"split_official": "#2a78d6", "split_random": "#eb6834", "split_grouped_v1": "#9b9a94",
                "split_grouped": "#1baf7a"}
SEEDS = [42, 43, 44]
GRID = "#e4e3df"
SIZE_BINS = [(0, 8, "< 8 px"), (8, 16, "8-16 px"), (16, np.inf, "> 16 px")]
DARK = 40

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


def group_members(groups):
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.flatnonzero(np.diff(inverse[order])) + 1
    return np.split(order, bounds)


def group_bootstrap_ci(y, p, groups, stat, n_boot, rng):
    """Cluster bootstrap for one prediction vector: resample groups, keep all their images."""
    return seed_bootstrap_ci(y, [p], groups, stat, n_boot, rng)


def seed_bootstrap_ci(y, preds, groups, stat, n_boot, rng):
    """Cluster bootstrap of the seed-mean of `stat`: each resample of groups scores every seed."""
    members = group_members(groups)
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), size=len(members))])
        values.append(np.mean([stat(y[idx], p[idx]) for p in preds]))
    return np.percentile(values, [2.5, 97.5])


def load(model, split, subset, seed):
    path = ROOT / "outputs" / "preds" / model / f"seed{seed}" / f"{split}_{subset}.csv"
    return pd.read_csv(path).sort_values("file").reset_index(drop=True) if path.exists() else None


def runs(model, split, subset="test"):
    """{seed: predictions} for the seeds that exist, all sorted by file."""
    out = {s: load(model, split, subset, s) for s in SEEDS}
    return {s: p for s, p in out.items() if p is not None}


def argmax(p):
    return p[PROB_COLS].to_numpy().argmax(1)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "outputs" / "figures" / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  saved {name}")


def main_results(group_of, n_boot, rng):
    rows = []
    for model in MODELS:
        for split in SPLITS:
            rs = runs(model, split)
            if not rs:
                continue
            first = next(iter(rs.values()))
            y = first["label"].to_numpy()
            preds = [argmax(p) for p in rs.values()]
            f1s = [macro_f1(y, p) for p in preds]
            lo, hi = seed_bootstrap_ci(y, preds, first["file"].map(group_of).to_numpy(), macro_f1, n_boot, rng)
            row = {"model": model, "split": split, "n": len(y), "seeds": len(rs),
                   "macro_f1": round(np.mean(f1s), 4), "sd": round(np.std(f1s, ddof=1), 4) if len(f1s) > 1 else np.nan,
                   "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}
            row.update({f"f1_seed{s}": round(f, 4) for s, f in zip(rs, f1s)})
            for k in sorted(CLASS_NAMES):
                row[f"recall_{CLASS_NAMES[k]}"] = round(np.mean([(p[y == k] == k).mean() for p in preds]), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def per_class_scores(y, p):
    """Precision, recall and F1 per class (CLASS_NAMES order) from the 3 x 3 confusion counts."""
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    precision = np.where(cm.sum(0) > 0, tp / np.maximum(cm.sum(0), 1), 0.0)
    recall = np.where(cm.sum(1) > 0, tp / np.maximum(cm.sum(1), 1), 0.0)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return precision, recall, f1


def per_class_results():
    """Per-class and macro precision / recall / F1 for every model and split: seed mean and SD."""
    rows = []
    for model in MODELS:
        for split in SPLITS:
            rs = runs(model, split)
            if not rs:
                continue
            y = next(iter(rs.values()))["label"].to_numpy()
            scores = np.array([per_class_scores(y, argmax(p)) for p in rs.values()])  # seeds x 3 metrics x 3 classes
            per_seed = {"precision": scores[:, 0], "recall": scores[:, 1], "f1": scores[:, 2]}
            for k in [*sorted(CLASS_NAMES), "macro"]:
                row = {"model": model, "split": split, "seeds": len(rs),
                       "class": "macro" if k == "macro" else CLASS_NAMES[k],
                       "support": int((y == k).sum()) if k != "macro" else len(y)}
                for metric, values in per_seed.items():
                    v = values[:, k] if k != "macro" else values.mean(1)
                    row[metric] = round(v.mean(), 4)
                    row[f"{metric}_sd"] = round(v.std(ddof=1), 4) if len(v) > 1 else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def pr_auc_results():
    """One-vs-rest PR-AUC (average precision) per class and macro: seed mean and SD."""
    rows = []
    for model in MODELS:
        for split in SPLITS:
            rs = runs(model, split)
            if not rs:
                continue
            y = next(iter(rs.values()))["label"].to_numpy()
            per_seed = {k: [] for k in sorted(CLASS_NAMES)}
            macro_vals = []
            for p in rs.values():
                probs = p[PROB_COLS].to_numpy()
                aps = [average_precision_score((y == k).astype(int), probs[:, k]) for k in sorted(CLASS_NAMES)]
                for k, ap in zip(sorted(CLASS_NAMES), aps):
                    per_seed[k].append(ap)
                macro_vals.append(float(np.mean(aps)))
            row = {"model": model, "split": split, "n": len(y), "seeds": len(rs)}
            for k in sorted(CLASS_NAMES):
                vals = np.array(per_seed[k])
                name = CLASS_NAMES[k]
                row[f"ap_{name}"] = round(vals.mean(), 4)
                row[f"ap_{name}_sd"] = round(vals.std(ddof=1), 4) if len(vals) > 1 else np.nan
            mv = np.array(macro_vals)
            row["macro_pr_auc"] = round(mv.mean(), 4)
            row["macro_pr_auc_sd"] = round(mv.std(ddof=1), 4) if len(mv) > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def paired(model_a, model_b, group_of, n_boot, rng, split="split_grouped"):
    a, b = runs(model_a, split), runs(model_b, split)
    if not a or not b:
        return None
    first = next(iter(a.values()))
    y = first["label"].to_numpy()
    pa, pb = [argmax(p) for p in a.values()], [argmax(p) for p in b.values()]
    members = group_members(first["file"].map(group_of).to_numpy())
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), size=len(members))])
        diffs.append(np.mean([macro_f1(y[idx], p[idx]) for p in pb]) - np.mean([macro_f1(y[idx], p[idx]) for p in pa]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    fa, fb = np.mean([macro_f1(y, p) for p in pa]), np.mean([macro_f1(y, p) for p in pb])
    return {"model_a": model_a, "model_b": model_b, "split": split, "seeds_a": len(a), "seeds_b": len(b),
            "macro_f1_a": round(fa, 4), "macro_f1_b": round(fb, 4), "difference": round(fb - fa, 4),
            "diff_lo": round(lo, 4), "diff_hi": round(hi, 4), "share_boot_le_0": round((diffs <= 0).mean(), 4)}


def leaked_flags(manifest, split):
    """Test images of `split` linked to a training image under the calibrated purge rule."""
    from group_images import PURGE_RULE, link_pairs
    files = manifest["file"].tolist()
    i, j = link_pairs(files, **PURGE_RULE)
    s = manifest[split].to_numpy()
    flag = np.zeros(len(files), bool)
    flag[i[(s[j] == "train") & (s[i] == "test")]] = True
    flag[j[(s[i] == "train") & (s[j] == "test")]] = True
    return pd.Series(flag, index=manifest["file"])


def leaked_clean(manifest, group_of, n_boot, rng):
    rows = []
    source = manifest.set_index("file")["source"]
    for split in ("split_official", "split_random"):
        leaked = leaked_flags(manifest, split)
        for model in ("hsv_rf", "mnv3_small", "mnv3_large"):
            rs = runs(model, split)
            if not rs:
                continue
            first = next(iter(rs.values()))
            for scope in ("all", "WEB"):
                in_scope = np.ones(len(first), bool) if scope == "all" else (first["file"].map(source) == "WEB").to_numpy()
                for name, mask in (("leaked", first["file"].map(leaked).to_numpy()), ("clean", ~first["file"].map(leaked).to_numpy())):
                    m = in_scope & mask
                    y = first.loc[m, "label"].to_numpy()
                    preds = [argmax(p)[m] for p in rs.values()]
                    lo, hi = seed_bootstrap_ci(y, preds, first.loc[m, "file"].map(group_of).to_numpy(), macro_f1, n_boot, rng)
                    rows.append({"model": model, "split": split, "scope": scope, "subset": name, "n": int(m.sum()),
                                 "macro_f1": round(np.mean([macro_f1(y, p) for p in preds]), 4),
                                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    return pd.DataFrame(rows)


def recall_by_size(manifest, input_size=224):
    side = manifest.set_index("file")["label_box_side"] * input_size
    rows = []
    for model in MODELS:
        rs = runs(model, "split_grouped")
        if not rs:
            continue
        first = next(iter(rs.values()))
        s = first["file"].map(side).to_numpy()
        y = first["label"].to_numpy()
        for label in (2, 1):
            for lo, hi, name in SIZE_BINS:
                m = (y == label) & (s >= lo) & (s < hi)
                rows.append({"model": model, "class": CLASS_NAMES[label], "size_bin": name, "n": int(m.sum()),
                             "recall": round(np.mean([(argmax(p)[m] == label).mean() for p in rs.values()]), 4) if m.any() else np.nan,
                             "any_alarm": round(np.mean([(argmax(p)[m] > 0).mean() for p in rs.values()]), 4) if m.any() else np.nan})
    return pd.DataFrame(rows)


def false_alarms(manifest, group_of, n_boot, rng, target=0.90):
    hard = pd.read_csv(META_DIR / "hard_negatives.csv").set_index("file")
    dark = manifest.set_index("file")["gray_mean"] < DARK
    rows = []
    for model in MODELS:
        val, test = runs(model, "split_grouped", "val"), runs(model, "split_grouped", "test")
        if not val or not test:
            continue
        first = next(iter(test.values()))
        files = first["file"]
        normal = (first["label"] == 0).to_numpy()
        cats = hard.reindex(files)[["cloud", "fog", "sunset"]].fillna(0).astype(int).to_numpy()
        ncat = cats.sum(1)
        subsets = {
            "positives (fire+smoke)": ~normal,
            "all normals": normal,
            "hard negatives (any)": normal & (ncat > 0),
            "cloud only": normal & (ncat == 1) & (cats[:, 0] == 1),
            "fog only": normal & (ncat == 1) & (cats[:, 1] == 1),
            "sunset only": normal & (ncat == 1) & (cats[:, 2] == 1),
            "2+ kinds": normal & (ncat > 1),
            "other normals": normal & (ncat == 0),
            "dark normals": normal & files.map(dark).to_numpy(),
        }
        alarms, fire_calls, thresholds, val_recall = [], [], [], []
        for seed in test:
            v, t = val[seed], test[seed]
            score_v = 1 - v.loc[v["label"] > 0, "p_normal"].to_numpy()
            thr = np.quantile(score_v, 1 - target)
            thresholds.append(thr)
            val_recall.append((score_v >= thr).mean())
            alarms.append(1 - t["p_normal"].to_numpy() >= thr)
            fire_calls.append(argmax(t) == 2)
        groups = files.map(group_of).to_numpy()
        for name, mask in subsets.items():
            if not mask.any():
                continue
            rate = lambda _y, a: a.mean()
            lo, hi = seed_bootstrap_ci(np.zeros(mask.sum(), int), [a[mask] for a in alarms], groups[mask], rate, n_boot, rng)
            rows.append({"model": model, "subset": name, "n": int(mask.sum()), "seeds": len(test),
                         "val_recall": round(np.mean(val_recall), 4),
                         "alarm_rate": round(np.mean([a[mask].mean() for a in alarms]), 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                         "argmax_fire_rate": round(np.mean([f[mask].mean() for f in fire_calls]), 4)})
    return pd.DataFrame(rows)


def false_alarms_fire90(manifest, group_of, n_boot, rng, target=0.90):
    """False alarms using a p(fire) threshold set on validation for 90% fire recall."""
    hard = pd.read_csv(META_DIR / "hard_negatives.csv").set_index("file")
    dark = manifest.set_index("file")["gray_mean"] < DARK
    rows = []
    for model in MODELS:
        val, test = runs(model, "split_grouped", "val"), runs(model, "split_grouped", "test")
        if not val or not test:
            continue
        first = next(iter(test.values()))
        files = first["file"]
        label = first["label"].to_numpy()
        normal = label == 0
        cats = hard.reindex(files)[["cloud", "fog", "sunset"]].fillna(0).astype(int).to_numpy()
        ncat = cats.sum(1)
        subsets = {
            "fire positives (label=2)": label == 2,
            "smoke (label=1)": label == 1,
            "all normals": normal,
            "hard negatives (any)": normal & (ncat > 0),
            "cloud only": normal & (ncat == 1) & (cats[:, 0] == 1),
            "fog only": normal & (ncat == 1) & (cats[:, 1] == 1),
            "sunset only": normal & (ncat == 1) & (cats[:, 2] == 1),
            "2+ kinds": normal & (ncat > 1),
            "other normals": normal & (ncat == 0),
            "dark normals": normal & files.map(dark).to_numpy(),
        }
        alarms, val_fire_recall = [], []
        for seed in test:
            v, t = val[seed], test[seed]
            score_v = v.loc[v["label"] == 2, "p_fire"].to_numpy()
            thr = np.quantile(score_v, 1 - target)
            val_fire_recall.append((score_v >= thr).mean())
            alarms.append(t["p_fire"].to_numpy() >= thr)
        groups = files.map(group_of).to_numpy()
        for name, mask in subsets.items():
            if not mask.any():
                continue
            rate = lambda _y, a: a.mean()
            lo, hi = seed_bootstrap_ci(np.zeros(mask.sum(), int), [a[mask] for a in alarms], groups[mask], rate, n_boot, rng)
            rows.append({"model": model, "subset": name, "n": int(mask.sum()), "seeds": len(test),
                         "val_fire_recall": round(np.mean(val_fire_recall), 4),
                         "alarm_rate": round(np.mean([a[mask].mean() for a in alarms]), 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    return pd.DataFrame(rows)


def plot_main(res):
    models = [m for m in MODELS if m in set(res["model"])]
    splits = [s for s in SPLITS if s in set(res["split"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    offsets = dict(zip(splits, np.linspace(-0.27, 0.27, len(splits))))
    for split in splits:
        part = res[res["split"] == split].set_index("model").reindex(models)
        y = np.arange(len(models)) + offsets[split]
        ax.errorbar(part["macro_f1"], y, xerr=[part["macro_f1"] - part["ci_lo"], part["ci_hi"] - part["macro_f1"]],
                    fmt="o", color=SPLIT_COLORS[split], ms=5, capsize=0, elinewidth=2, label=SPLIT_NAMES[split])
        for xv, hi, yv in zip(part["macro_f1"], part["ci_hi"], y):
            if not np.isnan(xv):
                ax.text(hi + 0.003, yv, f"{xv:.3f}", va="center", fontsize=6.5, color=INK_2)
    ax.set_yticks(range(len(models)), [MODELS[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("Test macro F1, mean of 3 seeds (95% CI, bootstrap over near-duplicate groups)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Scores drop once near-duplicates are kept apart", loc="left")
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4)
    save(fig, "fig_results_main")


def plot_leaked_clean(lc, res):
    part = lc[(lc["split"] == "split_random")]
    models = [m for m in ("hsv_rf", "mnv3_small", "mnv3_large") if m in set(part["model"])]
    grouped = res[res["split"] == "split_grouped"].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, scope in zip(axes, ("all", "WEB")):
        p = part[part["scope"] == scope].set_index(["model", "subset"])
        for i, m in enumerate(models):
            a, b = p.loc[(m, "leaked"), "macro_f1"], p.loc[(m, "clean"), "macro_f1"]
            ax.plot([b, a], [i, i], color=GRID, linewidth=3, zorder=1)
            ax.scatter(a, i, s=50, color=SPLIT_COLORS["split_random"], zorder=3, label="leaked" if i == 0 else None)
            ax.scatter(b, i, s=50, facecolor="white", edgecolor=SPLIT_COLORS["split_random"], linewidth=2, zorder=3,
                       label="clean" if i == 0 else None)
            if scope == "all" and m in grouped.index:
                ax.scatter(grouped.loc[m, "macro_f1"], i, s=50, marker="D", color=SPLIT_COLORS["split_grouped"], zorder=3,
                           label="group-aware v2 (own model)" if i == 0 else None)
            ax.text(a, i - 0.28, f"{a:.3f}", fontsize=7, color=INK_2, ha="center")
            ax.text(b, i - 0.28, f"{b:.3f}", fontsize=7, color=INK_2, ha="center")
        ax.set_title("All random-split test images" if scope == "all" else "WEB images only", loc="left")
        ax.set_xlabel("Test macro F1 (mean of 3 seeds)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models)), [MODELS[m] for m in models])
    axes[0].set_ylim(len(models) - 0.5, -0.9)
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=3)
    fig.tight_layout()
    save(fig, "fig_leaked_vs_clean")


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
    axes[0].set_ylabel("Recall (group-aware v2 test)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles, labels, fontsize=7.5, loc="upper left", ncol=len(models), bbox_to_anchor=(0.06, 1.0))
    save(fig, "fig_recall_by_size")


def plot_false_alarms(fa):
    order = ["other normals", "cloud only", "fog only", "sunset only", "2+ kinds", "dark normals"]
    models = [m for m in MODELS if m in set(fa["model"])]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        v = fa[fa["model"] == m].set_index("subset").reindex(order)
        x = np.arange(len(order)) + (j - (len(models) - 1) / 2) * width
        ax.bar(x, v["alarm_rate"], width=width * 0.92, color=MODEL_COLORS[m], label=MODELS[m],
               yerr=[v["alarm_rate"] - v["ci_lo"], v["ci_hi"] - v["alarm_rate"]], error_kw={"elinewidth": 0.8, "ecolor": INK_2})
    ns = fa[fa["model"] == models[0]].set_index("subset").reindex(order)["n"]
    ax.set_xticks(range(len(order)), [f"{o}\n(n={n})" for o, n in zip(order, ns)], fontsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("False alarm rate")
    ax.grid(axis="x", visible=False)
    ax.set_title("False alarms on normal test images at 90% validation fire/smoke recall (v2)", loc="left", pad=22)
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models))
    save(fig, "fig_false_alarms")


def plot_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, arch in zip(axes, ["small", "large"]):
        for split in ("split_official", "split_random", "split_grouped"):
            for seed in SEEDS:
                path = ROOT / "outputs" / "logs" / f"mnv3_{arch}_{split}_seed{seed}.csv"
                if path.exists():
                    h = pd.read_csv(path)
                    ax.plot(h["epoch"], h["val_macro_f1"], color=SPLIT_COLORS[split], linewidth=1.5, alpha=0.8,
                            label=SPLIT_NAMES[split] if seed == SEEDS[0] else None)
        ax.set_title(f"MobileNetV3-{arch.capitalize()} (3 seeds each)", loc="left")
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Validation macro F1")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_training_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-class-only", action="store_true",
                        help="write only results_per_class.csv (no bootstrap, other tables untouched)")
    parser.add_argument("--extra-tables-only", action="store_true",
                        help="write only results_pr_auc.csv and results_false_alarms_fire90.csv")
    args = parser.parse_args()
    tables = ROOT / "outputs" / "tables"
    (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)

    pd.set_option("display.width", 220)
    rng = lambda k: np.random.default_rng(args.seed + k)   # one generator per table keeps each table reproducible

    if args.extra_tables_only:
        manifest = pd.read_csv(META_DIR / "manifest.csv").merge(pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]], on="file")
        group_of = manifest.set_index("file")["group_id"]
        pr = pr_auc_results()
        pr.to_csv(tables / "results_pr_auc.csv", index=False)
        print("PR-AUC (average precision, one-vs-rest, test, seed mean):\n" + pr.to_string(index=False))
        fa90 = false_alarms_fire90(manifest, group_of, args.n_boot, rng(4))
        fa90.to_csv(tables / "results_false_alarms_fire90.csv", index=False)
        print("\nFalse alarms at 90% validation fire recall (v2 test):\n" + fa90.to_string(index=False))
        return

    pc = per_class_results()
    pc.to_csv(tables / "results_per_class.csv", index=False)
    print("Per-class precision / recall / F1 (test, seed mean):\n" + pc.to_string(index=False))
    if args.per_class_only:
        return

    manifest = pd.read_csv(META_DIR / "manifest.csv").merge(pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]], on="file")
    group_of = manifest.set_index("file")["group_id"]

    pr = pr_auc_results()
    pr.to_csv(tables / "results_pr_auc.csv", index=False)
    print("\nPR-AUC (average precision, one-vs-rest, test, seed mean):\n" + pr.to_string(index=False))

    res = main_results(group_of, args.n_boot, rng(0))
    res.to_csv(tables / "results_main.csv", index=False)
    print("Main results (test):\n" + res.to_string(index=False))
    pairs = [paired(a, b, group_of, args.n_boot, rng(1)) for a, b in
             (("hsv_rf", "mnv3_small"), ("mnv3_small", "mnv3_large"), ("mnv3_large", "mnv3_large_384"))]
    pairs = pd.DataFrame([p for p in pairs if p])
    pairs.to_csv(tables / "results_paired.csv", index=False)
    print("\nPaired differences (group-aware v2 test):\n" + pairs.to_string(index=False))
    lc = leaked_clean(manifest, group_of, args.n_boot, rng(2))
    lc.to_csv(tables / "results_leaked_clean.csv", index=False)
    print("\nLeaked vs clean test images:\n" + lc.to_string(index=False))
    bs = recall_by_size(manifest)
    bs.to_csv(tables / "results_by_size.csv", index=False)
    print("\nRecall by object size (group-aware v2 test):\n" + bs.to_string(index=False))
    fa = false_alarms(manifest, group_of, args.n_boot, rng(3))
    fa.to_csv(tables / "results_false_alarms.csv", index=False)
    print("\nFalse alarms (group-aware v2 test):\n" + fa.to_string(index=False))
    fa90 = false_alarms_fire90(manifest, group_of, args.n_boot, rng(4))
    fa90.to_csv(tables / "results_false_alarms_fire90.csv", index=False)
    print("\nFalse alarms at 90% validation fire recall (v2 test):\n" + fa90.to_string(index=False))

    print("\nFigures:")
    plot_main(res)
    plot_leaked_clean(lc, res)
    plot_by_size(bs)
    plot_false_alarms(fa)
    plot_training_curves()
    for model in MODELS:
        preds = {s: runs(model, s).get(SEEDS[0]) for s in ("split_official", "split_random", "split_grouped")}
        preds = {s: p for s, p in preds.items() if p is not None}
        if preds:
            plot_confusions(preds, f"{MODELS[model]}: test confusion matrices, seed {SEEDS[0]} (row-normalized)",
                            ROOT / "outputs" / "figures" / f"fig_confusion_{model}")
            print(f"  saved fig_confusion_{model}")


if __name__ == "__main__":
    main()
