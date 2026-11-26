"""Metrics and figures shared by all models. Prediction files have columns
file, label, p_normal, p_smoke, p_fire."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from common import CLASS_NAMES

PROB_COLS = [f"p_{CLASS_NAMES[k]}" for k in sorted(CLASS_NAMES)]
SPLIT_NAMES = {"split_official": "Official split", "split_random": "Random split",
               "split_grouped": "Group-aware split"}
INK, INK_2 = "#0b0b0b", "#52514e"


def summarize(preds):
    """Accuracy, macro F1 and per-class recall from a prediction DataFrame (argmax decision)."""
    y = preds["label"].to_numpy()
    p = preds[PROB_COLS].to_numpy().argmax(1)
    rec = recall_score(y, p, labels=sorted(CLASS_NAMES), average=None, zero_division=0)
    row = {"n": len(y), "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}
    row.update({f"recall_{CLASS_NAMES[k]}": r for k, r in zip(sorted(CLASS_NAMES), rec)})
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def plot_confusions(preds_by_split, title, path_stem):
    """One row-normalized confusion matrix per split, saved as PNG and PDF."""
    order = [0, 1, 2]
    names = [CLASS_NAMES[k] for k in order]
    fig, axes = plt.subplots(1, len(preds_by_split), figsize=(2.6 * len(preds_by_split) + 0.4, 2.7))
    for ax, (split, preds) in zip(np.atleast_1d(axes), preds_by_split.items()):
        y = preds["label"].to_numpy()
        p = preds[PROB_COLS].to_numpy().argmax(1)
        cm = confusion_matrix(y, p, labels=order, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), names, fontsize=8)
        ax.set_yticks(range(3), names, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8, color=INK_2)
        ax.set_title(f"{SPLIT_NAMES.get(split, split)}\nmacro F1 = {f1_score(y, p, average='macro'):.3f}", fontsize=9)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("True", fontsize=8, color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
