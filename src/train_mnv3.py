"""Fine-tune an ImageNet-pretrained MobileNetV3 on one split.

Images are squashed to size x size without cropping (as in the HSV baseline), because a center crop
of a 16:9 frame would drop the sides where small fires often are. Training adds a mild random
resized crop (85-100% of the area), horizontal flips and small brightness/contrast/saturation
changes; hue is never changed because color is the main cue for fire.

The checkpoint with the best validation macro F1 is kept (early stopping on that metric), and its
validation and test probabilities are written in the same format as the baseline.

Inputs:  metadata/manifest.csv, data/processed/short<cache>/ (see cache_images.py)
Outputs: outputs/preds/<run>/seed<seed>/<split>_{val,test}.csv, outputs/logs/<run>_<split>_seed<seed>.csv,
         outputs/models/<run>_<split>_seed<seed>.pt (not tracked)
"""
import argparse
import math
import os
import time

# Data-loader workers only decode and resize images. Without this, every worker starts OpenBLAS/OpenMP
# with one thread per logical core (28 here) and the workers run out of memory on Windows.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")
# Required by torch.use_deterministic_algorithms for cuBLAS
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.transforms import v2

from common import META_DIR, PROCESSED_DIR, ROOT
from metrics import PROB_COLS

ARCHS = {
    "small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V1),
}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ImageSet(Dataset):
    def __init__(self, root, files, labels, transform):
        self.root, self.files, self.labels, self.transform = root, files, labels, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = decode_jpeg(read_file(str(self.root / self.files[i])), mode=ImageReadMode.RGB)
        return self.transform(img), self.labels[i]


def transforms(size, train):
    steps = [v2.Resize((size, size), antialias=True)]
    if train:
        steps += [v2.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
                  v2.RandomHorizontalFlip(),
                  v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0)]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(steps)


def build_model(arch, pretrained=True):
    fn, weights = ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    head = model.classifier[3]
    model.classifier[3] = nn.Linear(head.in_features, 3)
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), 1).cpu())
    return torch.cat(probs).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=list(ARCHS), required=True)
    parser.add_argument("--split", choices=["split_official", "split_random", "split_grouped", "split_grouped_v1"], required=True)
    parser.add_argument("--size", type=int, default=224, help="network input size")
    parser.add_argument("--cache", type=int, default=256, help="short side of the cached images")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="stop after this many epochs without val gain")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0, help="extra loader processes; 0 is fast enough and avoids memory errors on Windows")
    parser.add_argument("--limit", type=int, default=0, help="use only this many images per subset (smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Deterministic training: the same seed gives the same model (version 1 used cudnn.benchmark)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = f"mnv3_{args.arch}" + ("" if args.size == 224 else f"_{args.size}")

    df = pd.read_csv(META_DIR / "manifest.csv")
    root = PROCESSED_DIR / f"short{args.cache}"
    parts = {}
    for subset in ("train", "val", "test"):
        part = df[df[args.split] == subset]
        if args.limit:
            part = part.sample(min(args.limit, len(part)), random_state=args.seed)
        parts[subset] = part.reset_index(drop=True)

    def loader(subset, train):
        p = parts[subset]
        ds = ImageSet(root, p["file"].tolist(), p["label"].to_numpy(), transforms(args.size, train))
        return DataLoader(ds, batch_size=args.batch, shuffle=train, drop_last=train, num_workers=args.workers,
                          pin_memory=True, persistent_workers=args.workers > 0,
                          generator=torch.Generator().manual_seed(args.seed))

    train_dl, val_dl, test_dl = loader("train", True), loader("val", False), loader("test", False)

    # Class weights inversely proportional to training frequency, normalized to mean 1
    counts = np.bincount(parts["train"]["label"], minlength=3)
    weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(args.arch).to(device)
    head = list(model.classifier[3].parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr_backbone},
                                   {"params": head, "lr": args.lr_head}], weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_dl)
    warmup = len(train_dl)  # one epoch of linear warm-up, then cosine decay

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out_models, out_logs = ROOT / "outputs" / "models", ROOT / "outputs" / "logs"
    out_preds = ROOT / "outputs" / "preds" / run / f"seed{args.seed}"
    for d in (out_models, out_logs, out_preds):
        d.mkdir(parents=True, exist_ok=True)
    ckpt = out_models / f"{run}_{args.split}_seed{args.seed}.pt"

    print(f"{run} on {args.split}: train {len(parts['train'])}, val {len(parts['val'])}, "
          f"test {len(parts['test'])} | class weights {weights.cpu().numpy().round(3)} | {device}")
    history, best_f1, bad_epochs = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, loss_sum, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        val_prob = predict(model, val_dl, device)
        val_f1 = f1_score(parts["val"]["label"], val_prob.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": round(loss_sum / n, 5), "val_macro_f1": round(val_f1, 5),
                        "seconds": round(time.time() - start, 1)})
        improved = val_f1 > best_f1
        if improved:
            best_f1, bad_epochs = val_f1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
        print(f"  epoch {epoch:2d}  loss {loss_sum / n:.4f}  val macro F1 {val_f1:.4f}"
              f"{'  *' if improved else ''}  ({time.time() - start:.0f}s)", flush=True)
        if bad_epochs >= args.patience:
            print(f"  early stop: no improvement for {args.patience} epochs")
            break
    pd.DataFrame(history).to_csv(out_logs / f"{run}_{args.split}_seed{args.seed}.csv", index=False)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    for subset, dl in (("val", val_dl), ("test", test_dl)):
        prob = predict(model, dl, device)
        out = parts[subset][["file", "label"]].copy()
        for k, col in enumerate(PROB_COLS):
            out[col] = prob[:, k].round(5)
        if not args.limit:
            out.to_csv(out_preds / f"{args.split}_{subset}.csv", index=False)
        f1 = f1_score(out["label"], prob.argmax(1), average="macro")
        print(f"  best checkpoint {subset} macro F1 = {f1:.4f}")


if __name__ == "__main__":
    main()
