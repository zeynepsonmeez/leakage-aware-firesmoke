"""Select and visualize five distinct failure cases of MobileNetV3-Large (v2, seed 42).

One error is drawn at random with a fixed seed (--seed 42), keeping at most one image per
near-duplicate group, from each of five error categories on the v2 test set:
  1. fog_false_alarm       normal fog-only image predicted as smoke
  2. small_fire            fire image with largest flame box < 8 px at 224x224 missed or called smoke
  3. fire_smoke_confusion  daytime fire/smoke confusion (excluding tiny < 8 px flames)
  4. night_error           error on a dark image (mean gray level < 40)
  5. suspected_label_error confident error (p >= 0.95) flagged as label_error in metadata/label_check.csv

Outputs:
  outputs/tables/failure_cases_v2.csv
  outputs/presentation/failure_cases_v2.png (kept local; contains WEB images)
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASS_NAMES, META_DIR, RAW_DIR, ROOT, imread
from metrics import PROB_COLS

# YOLO class id -> (BGR color, display name); matches src/error_analysis.py
BOX_STYLES = {
    "1": ((52, 104, 235), "fire box"),    # #eb6834
    "0": ((122, 175, 27), "smoke box"),   # #1baf7a
}
INK, INK_2, ERR_COLOR = "#0b0b0b", "#52514e", "#d63b2a"

# Concise 2-3 sentence visual reasons keyed by relative image path.
REASONS = {
    "train/images/AoF00000.jpg": (
        "This normal AoF frame shows a hillside seen through hazy air, with blurred water "
        "droplets/smudges on the lens/window at left and upper right. With no bounding boxes "
        "in the ground truth, the diffuse grey-white patches visually resemble faint smoke "
        "plumes, causing a confident false alarm (p_smoke = 1.000)."
    ),
    "train/images/WEB08754.jpg": (
        "A large smoke plume covers roughly a quarter of the image, while the only labeled "
        "flame box shrinks to 5.6 px on its short side once resized to 224x224. Because the "
        "flame virtually disappears at classification resolution, the model predicts smoke "
        "(p_smoke = 0.981, p_fire = 0.017) — still raising an alarm, but missing the fire label."
    ),
    "train/images/WEB08010.jpg": (
        "The labeled smoke haze occupies the upper portion of the frame, while two fire trucks "
        "in the lower foreground cast bright orange-red light across their reflective markings "
        "and the dry grass. No open flame is visible, yet the intense orange-red illumination "
        "makes the model predict fire with certainty (p_fire = 1.000)."
    ),
    "train/images/WEB07867.jpg": (
        "In this dark night frame (mean gray 37.0), only a smoke box is annotated over the "
        "rising plume, so the image receives the label smoke. However, a bright orange fire "
        "glow is clearly visible at the base of the plume inside the bottom of the box without "
        "a fire annotation; the model responds to that glow and predicts fire (p_fire = 0.915)."
    ),
    "train/images/WEB06057.jpg": (
        "Two large bounding boxes drawn over thick black smoke rising from a high-rise building "
        "are mistakenly tagged as YOLO class 1 (fire) instead of class 0 (smoke), with no "
        "visible flames inside either box. The model's confident smoke prediction "
        "(p_smoke = 1.000) is correct; this error was confirmed as a label error in metadata/label_check.csv."
    ),
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "text.color": INK,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def draw_yolo_boxes(img_bgr, rel_file):
    """Draw YOLO ground-truth bounding boxes on a copy of img_bgr."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    label_path = (RAW_DIR / rel_file).parent.parent / "labels" / (Path(rel_file).stem + ".txt")
    if not label_path.exists():
        return out
    thickness = max(2, round(min(h, w) / 180))
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls_id, xc, yc, bw, bh = line.split()
        xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
        x1 = int(round((xc - bw / 2) * w))
        y1 = int(round((yc - bh / 2) * h))
        x2 = int(round((xc + bw / 2) * w))
        y2 = int(round((yc + bh / 2) * h))
        color = BOX_STYLES.get(cls_id, ((255, 255, 255), "box"))[0]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def pick_one(df, mask, used_files, used_groups, rng, label):
    base = mask & (~df["file"].isin(used_files))
    preferred = df.loc[base & (~df["group_id"].isin(used_groups))]
    pool = preferred if not preferred.empty else df.loc[base]
    if pool.empty:
        raise ValueError(f"No eligible image found for failure category: {label}")
    row = pool.sort_values("file").iloc[int(rng.integers(len(pool)))]
    used_files.add(row["file"])
    used_groups.add(row["group_id"])
    return row


def render_figure(selected, seed, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2))
    flat = axes.ravel()
    for idx, rec in enumerate(selected):
        ax = flat[idx]
        img_bgr = imread(RAW_DIR / rec["file"])
        img_box = draw_yolo_boxes(img_bgr, rec["file"])
        ax.imshow(cv2.cvtColor(img_box, cv2.COLOR_BGR2RGB))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        line1 = f"Case {rec['case_id']}: {rec['display_type']}"
        line2 = (f"True: {rec['true_label']} | Pred: {rec['pred_label']}  "
                 f"(N {rec['p_normal']:.2f}  S {rec['p_smoke']:.2f}  F {rec['p_fire']:.2f})")
        ax.set_title(f"{line1}\n{line2}", fontsize=8.0, color=ERR_COLOR, pad=4)
        tag = f"{Path(rec['file']).stem} ({rec['source']})"
        ax.text(0.015, 0.035, tag, transform=ax.transAxes, fontsize=6.5, color="white",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.55, edgecolor="none"))

    # Sixth panel: box legend and selection rule
    leg_ax = flat[5]
    leg_ax.axis("off")
    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.text(0.05, 0.88, "Legend & selection rule", fontsize=10, fontweight="bold", color=INK)
    leg_ax.add_patch(plt.Rectangle((0.05, 0.72), 0.07, 0.06, fill=False, edgecolor="#eb6834", linewidth=2.2))
    leg_ax.text(0.15, 0.75, "YOLO fire box (class 1)", va="center", fontsize=8.5, color=INK)
    leg_ax.add_patch(plt.Rectangle((0.05, 0.61), 0.07, 0.06, fill=False, edgecolor="#1baf7a", linewidth=2.2))
    leg_ax.text(0.15, 0.64, "YOLO smoke box (class 0)", va="center", fontsize=8.5, color=INK)
    rule_text = (
        "Model: MobileNetV3-Large (224x224)\n"
        "Split: group-aware v2 test, seed 42\n"
        f"Sampling: fixed seed ({seed}), sorted\n"
        "candidates, one image per group\n\n"
        "Categories:\n"
        "1. Fog-only normal called smoke\n"
        "2. Small fire (< 8 px at 224x224)\n"
        "3. Daytime fire/smoke confusion\n"
        "4. Night error (mean gray < 40)\n"
        "5. Confident label error (p >= 0.95)"
    )
    leg_ax.text(0.05, 0.52, rule_text, va="top", fontsize=7.8, color=INK_2, linespacing=1.45)

    fig.suptitle("Five Distinct Failure Cases — MobileNetV3-Large (v2 test, seed 42)",
                 x=0.5, y=0.985, fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=2.4, w_pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT)}")


def render_gradcam_figure(selected, out_path):
    """Render side-by-side original+boxes and Grad-CAM overlays for the 5 failure cases."""
    import torch
    from pytorch_grad_cam import GradCAM

    from common import PROCESSED_DIR
    from gradcam import SIZE, boxes, load_image, run_cam
    from train_mnv3 import build_model

    ckpt = ROOT / "outputs" / "models" / "mnv3_large_split_grouped_seed42.pt"
    if not ckpt.exists() or not (PROCESSED_DIR / "short256").exists():
        print("Skipping Grad-CAM figure: checkpoint or short256 cache not found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("large", pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    cam = GradCAM(model=model, target_layers=[model.features[-1]])

    name_to_id = {v: k for k, v in CLASS_NAMES.items()}
    files = [r["file"] for r in selected]
    pred_ids = [name_to_id[r["pred_label"]] for r in selected]
    maps = run_cam(cam, files, pred_ids, device)

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.2))
    flat = axes.ravel()
    for idx, (rec, m) in enumerate(zip(selected, maps)):
        img_rgb = load_image(rec["file"]).permute(1, 2, 0).numpy()
        img_bgr = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), (SIZE, SIZE),
                             interpolation=cv2.INTER_AREA)
        heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
        over = cv2.addWeighted(img_bgr, 0.55, heat, 0.45, 0)
        for cls_id, x, y, w, h in boxes(rec["file"]):
            color = BOX_STYLES.get(cls_id, ((255, 255, 255), "box"))[0]
            x0, y0 = int((x - w / 2) * SIZE), int((y - h / 2) * SIZE)
            x1, y1 = int((x + w / 2) * SIZE), int((y + h / 2) * SIZE)
            for canvas in (img_bgr, over):
                cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1)
        pair = np.hstack([img_bgr, np.full((SIZE, 4, 3), 255, np.uint8), over])
        ax = flat[idx]
        ax.imshow(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(
            f"Case {rec['case_id']}: {Path(rec['file']).stem}\n"
            f"{rec['true_label']} -> {rec['pred_label']} (target: {rec['pred_label']})",
            fontsize=8.0, color=ERR_COLOR, pad=4,
        )

    leg_ax = flat[5]
    leg_ax.axis("off")
    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.text(0.05, 0.88, "Grad-CAM Legend", fontsize=10, fontweight="bold", color=INK)
    leg_ax.text(0.05, 0.74, "Left: 224x224 input + YOLO boxes", fontsize=8.2, color=INK_2)
    leg_ax.text(0.05, 0.64, "Right: Grad-CAM for predicted class", fontsize=8.2, color=INK_2)
    leg_ax.add_patch(plt.Rectangle((0.05, 0.46), 0.08, 0.07, fill=False, edgecolor="#eb6834", linewidth=2.0))
    leg_ax.text(0.16, 0.495, "YOLO fire box (class 1)", va="center", fontsize=8.2, color=INK)
    leg_ax.add_patch(plt.Rectangle((0.05, 0.34), 0.08, 0.07, fill=False, edgecolor="#1baf7a", linewidth=2.0))
    leg_ax.text(0.16, 0.375, "YOLO smoke box (class 0)", va="center", fontsize=8.2, color=INK)
    leg_ax.text(0.05, 0.21, "Model: MobileNetV3-Large (v2, seed 42)\nLayer: features[-1] (7x7 map, coarse)",
                va="top", fontsize=7.8, color=INK_2, linespacing=1.45)

    fig.suptitle("Grad-CAM on Five v2 Failure Cases (MobileNetV3-Large, seed 42)",
                 x=0.5, y=0.985, fontsize=11.0, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=1.6, w_pad=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gradcam", action="store_true", help="skip Grad-CAM overlay generation")
    args = parser.parse_args()

    manifest = pd.read_csv(META_DIR / "manifest.csv")[["file", "source", "group_id", "label_box_side"]]
    phash = pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]]
    hard = pd.read_csv(META_DIR / "hard_negatives.csv")[["file", "cloud", "fog", "sunset"]]
    lc = pd.read_csv(META_DIR / "label_check.csv")[["file", "verdict"]]
    pr = pd.read_csv(ROOT / "outputs" / "preds" / "mnv3_large" / "seed42" / "split_grouped_test.csv")

    df = (pr.merge(manifest, on="file")
            .merge(phash, on="file")
            .merge(hard, on="file", how="left")
            .fillna({"cloud": 0, "fog": 0, "sunset": 0})
            .merge(lc, on="file", how="left"))
    probs = df[PROB_COLS].to_numpy()
    df["pred"] = probs.argmax(1)
    df["p_pred"] = probs.max(1)
    df["box_px_224"] = (df["label_box_side"] * 224).round(2)
    err = df[df["pred"] != df["label"]].copy()

    rng = np.random.default_rng(args.seed)
    used_files, used_groups = set(), set()
    specs = [
        ("fog_false_alarm", "Fog mistaken for smoke",
         (err["label"] == 0) & (err["pred"] == 1) & (err["fog"] == 1) & (err["cloud"] == 0) & (err["sunset"] == 0)),
        ("small_fire", "Small fire (< 8 px)",
         (err["label"] == 2) & (err["pred"] != 2) & (err["box_px_224"] < 8)),
        ("fire_smoke_confusion", "Fire/smoke confusion",
         (((err["label"] == 2) & (err["pred"] == 1) & (err["box_px_224"] >= 8))
          | ((err["label"] == 1) & (err["pred"] == 2))) & (err["gray_mean"] >= 40)),
        ("night_error", "Night error",
         err["gray_mean"] < 40),
        ("suspected_label_error", "Suspected label error",
         (err["p_pred"] >= 0.95) & (err["verdict"] == "label_error")),
    ]

    selected = []
    for case_id, (error_type, display_type, mask) in enumerate(specs, start=1):
        if error_type == "suspected_label_error" and not mask.any():
            mask = err["p_pred"] >= 0.95
        row = pick_one(err, mask, used_files, used_groups, rng, error_type)
        rec = {
            "case_id": case_id,
            "error_type": error_type,
            "display_type": display_type,
            "file": row["file"],
            "source": row["source"],
            "group_id": int(row["group_id"]),
            "true_label": CLASS_NAMES[int(row["label"])],
            "pred_label": CLASS_NAMES[int(row["pred"])],
            "p_normal": round(float(row["p_normal"]), 5),
            "p_smoke": round(float(row["p_smoke"]), 5),
            "p_fire": round(float(row["p_fire"]), 5),
            "gray_mean": round(float(row["gray_mean"]), 2),
            "box_px_224": "" if pd.isna(row["box_px_224"]) else float(row["box_px_224"]),
            "reason": REASONS.get(row["file"], ""),
        }
        selected.append(rec)

    csv_cols = [
        "case_id", "error_type", "file", "source", "group_id",
        "true_label", "pred_label", "p_normal", "p_smoke", "p_fire",
        "gray_mean", "box_px_224", "reason",
    ]
    csv_path = ROOT / "outputs" / "tables" / "failure_cases_v2.csv"
    pd.DataFrame(selected)[csv_cols].to_csv(csv_path, index=False)
    print(f"Saved {csv_path.relative_to(ROOT)}")
    for r in selected:
        print(f"  Case {r['case_id']} [{r['error_type']}]: {r['file']} "
              f"({r['true_label']} -> {r['pred_label']}, "
              f"N={r['p_normal']:.3f} S={r['p_smoke']:.3f} F={r['p_fire']:.3f}, "
              f"gray={r['gray_mean']}, box={r['box_px_224']})")

    render_figure(selected, args.seed, ROOT / "outputs" / "presentation" / "failure_cases_v2.png")
    if not args.no_gradcam:
        render_gradcam_figure(selected, ROOT / "outputs" / "presentation" / "failure_cases_v2_gradcam.png")


if __name__ == "__main__":
    main()
