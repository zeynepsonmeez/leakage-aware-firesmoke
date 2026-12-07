"""Grad-CAM for MobileNetV3-Large trained on the group-aware split.

1. Example heat maps for chosen test images (correct fire/smoke, false alarms, misses, label errors).
   They contain dataset images and go to outputs/presentation/ (kept local).
2. Box energy: for every correctly classified fire/smoke test image, the share of the Grad-CAM mass that
   falls inside the label's boxes, compared with the share of the image the boxes cover. A model that
   looks at the flames or smoke puts much more of its attention inside the boxes than their area; a
   "dark means fire" shortcut would show up as night images with attention outside the boxes.

Images are squashed to 224 x 224 exactly as in training, so normalized YOLO boxes map directly.
The last MobileNetV3 feature map is 7 x 7 at this size, so heat maps are coarse.

Outputs: outputs/tables/gradcam_box_energy.csv, outputs/tables/gradcam_box_energy_summary.csv,
         outputs/figures/fig_gradcam_box_energy.{png,pdf}, outputs/presentation/gradcam_examples.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision.io import ImageReadMode, decode_jpeg, read_file

from common import CLASS_NAMES, META_DIR, PROCESSED_DIR, RAW_DIR, ROOT
from train_mnv3 import build_model, transforms

SIZE = 224
LABEL_TO_YOLO = {2: "1", 1: "0"}  # project label -> YOLO class id of its boxes
EXAMPLES = [  # (stem, why it is shown); correct fire/smoke examples are added automatically
    ("WEB01284", "fog on a hill, false alarm"), ("AoF03999", "fogged lens, false alarm"),
    ("WEB10347", "white tree, false alarm"), ("WEB10263", "sun through leaves, false alarm"),
    ("WEB07313", "large smoke column, missed"), ("AoF04408", "night glow"),
    ("WEB04805", "flames labeled as smoke"),
]


def load_image(file):
    img = decode_jpeg(read_file(str(PROCESSED_DIR / "short256" / file)), mode=ImageReadMode.RGB)
    return img


def boxes(file, yolo_ids=None):
    """Normalized (x, y, w, h) boxes of the given YOLO ids (all boxes if None)."""
    path = (RAW_DIR / file).parent.parent / "labels" / (Path(file).stem + ".txt")
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            k, *xywh = line.split()
            if yolo_ids is None or k in yolo_ids:
                out.append((k, *map(float, xywh)))
    return out


def box_mask(bxs):
    mask = np.zeros((SIZE, SIZE), bool)
    for _, x, y, w, h in bxs:
        x0, x1 = int(max(0, (x - w / 2) * SIZE)), int(min(SIZE, np.ceil((x + w / 2) * SIZE)))
        y0, y1 = int(max(0, (y - h / 2) * SIZE)), int(min(SIZE, np.ceil((y + h / 2) * SIZE)))
        mask[y0:y1, x0:x1] = True
    return mask


def run_cam(cam, files, classes, device, batch=32):
    tf = transforms(SIZE, train=False)
    maps = []
    for i in range(0, len(files), batch):
        x = torch.stack([tf(load_image(f)) for f in files[i:i + batch]]).to(device)
        targets = [ClassifierOutputTarget(int(c)) for c in classes[i:i + batch]]
        maps.append(cam(input_tensor=x, targets=targets))
    return np.concatenate(maps)


def box_energy(cam, df, device):
    pos = df[(df["label"] > 0) & (df["pred"] == df["label"])].reset_index(drop=True)
    maps = run_cam(cam, pos["file"].tolist(), pos["pred"].tolist(), device)
    rows = []
    for r, m in zip(pos.itertuples(), maps):
        mask = box_mask(boxes(r.file, {LABEL_TO_YOLO[r.label]}))
        if not mask.any() or m.sum() == 0:
            continue
        rows.append({"file": r.file, "class": CLASS_NAMES[r.label], "dark": r.dark,
                     "box_area_share": round(mask.mean(), 4), "cam_share_in_box": round(m[mask].sum() / m.sum(), 4)})
    res = pd.DataFrame(rows)
    res["ratio"] = (res["cam_share_in_box"] / res["box_area_share"]).round(3)
    return res


def plot_energy(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from metrics import INK_2
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#e4e3df", "axes.grid": True, "grid.color": "#e4e3df",
                         "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    labels = [f"{c}\n{'night' if d else 'day'} (n={n})" for c, d, n in zip(summary["class"], summary["dark"], summary["n"])]
    x = np.arange(len(summary))
    ax.bar(x - 0.18, summary["median_box_area_share"], 0.34, color="#c3c2b7", label="Share of image covered by boxes")
    ax.bar(x + 0.18, summary["median_cam_share_in_box"], 0.34, color="#1f5fae", label="Share of Grad-CAM inside boxes")
    ax.set_xticks(x, labels, fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Median over images", color=INK_2)
    ax.grid(axis="x", visible=False)
    ax.set_title("Where MobileNetV3-Large looks on correctly classified test images", loc="left", pad=22)
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def example_sheet(cam, df, device, path):
    by_stem = df.set_index(df["file"].map(lambda f: Path(f).stem))
    chosen = []
    for cls, name in ((2, "fire"), (1, "smoke")):
        ok = df[(df["label"] == cls) & (df["pred"] == cls) & ~df["dark"]].sort_values("p_pred", ascending=False)
        chosen += [(f, f"correct {name}") for f in ok["file"].head(2)]
    chosen += [(by_stem.loc[s, "file"], why) for s, why in EXAMPLES if s in by_stem.index]
    files = [f for f, _ in chosen]
    preds = df.set_index("file").loc[files, "pred"].tolist()
    maps = run_cam(cam, files, preds, device)
    cells = []
    for (f, why), m in zip(chosen, maps):
        r = df.set_index("file").loc[f]
        img = cv2.resize(cv2.cvtColor(load_image(f).permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR), (SIZE, SIZE),
                         interpolation=cv2.INTER_AREA)
        heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
        over = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
        for k, x, y, w, h in boxes(f):
            color = (52, 104, 235) if k == "1" else (122, 175, 27)
            for canvas in (img, over):
                cv2.rectangle(canvas, (int((x - w / 2) * SIZE), int((y - h / 2) * SIZE)),
                              (int((x + w / 2) * SIZE), int((y + h / 2) * SIZE)), color, 1)
        pair = np.hstack([img, np.full((SIZE, 4, 3), 255, np.uint8), over])
        head = np.full((34, pair.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{Path(f).stem}: {why}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(head, f"label {CLASS_NAMES[r['label']]}, pred {CLASS_NAMES[r['pred']]} ({r['p_pred']:.2f})", (3, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        cells.append(np.vstack([head, pair, np.full((10, pair.shape[1], 3), 255, np.uint8)]))
    while len(cells) % 3:
        cells.append(np.full_like(cells[0], 255))
    gap = np.full((cells[0].shape[0], 16, 3), 255, np.uint8)
    rows = [np.hstack([cells[i], gap, cells[i + 1], gap, cells[i + 2]]) for i in range(0, len(cells), 3)]
    cv2.imencode(".png", np.vstack(rows))[1].tofile(str(path))
    print(f"  saved {Path(path).name} ({len(chosen)} examples)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mnv3_large_split_grouped")
    parser.add_argument("--dark-threshold", type=float, default=40)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model("large")
    model.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"{args.model}.pt", map_location=device))
    model.to(device).eval()
    cam = GradCAM(model=model, target_layers=[model.features[-1]])

    pr = pd.read_csv(ROOT / "outputs" / "preds" / "mnv3_large" / "split_grouped_test.csv")
    pr = pr.merge(pd.read_csv(META_DIR / "phash.csv")[["file", "gray_mean"]], on="file")
    probs = pr[["p_normal", "p_smoke", "p_fire"]].to_numpy()
    pr["pred"], pr["p_pred"] = probs.argmax(1), probs.max(1)
    pr["dark"] = pr["gray_mean"] < args.dark_threshold

    tables = ROOT / "outputs" / "tables"
    energy = box_energy(cam, pr, device)
    energy.to_csv(tables / "gradcam_box_energy.csv", index=False)
    summary = (energy.groupby(["class", "dark"])
               .agg(n=("file", "size"), median_box_area_share=("box_area_share", "median"),
                    median_cam_share_in_box=("cam_share_in_box", "median"), median_ratio=("ratio", "median"),
                    share_mostly_outside=("cam_share_in_box", lambda s: round((s < 0.5).mean(), 4)))
               .reset_index().sort_values(["class", "dark"], ascending=[True, True]))
    summary.to_csv(tables / "gradcam_box_energy_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print("Grad-CAM mass inside label boxes (correctly classified fire/smoke, group-aware test):")
    print(summary.to_string(index=False))

    plot_energy(summary, ROOT / "outputs" / "figures" / "fig_gradcam_box_energy")
    print("  saved fig_gradcam_box_energy")
    example_sheet(cam, pr, device, ROOT / "outputs" / "presentation" / "gradcam_examples.png")


if __name__ == "__main__":
    main()
