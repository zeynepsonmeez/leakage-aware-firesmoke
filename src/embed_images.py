"""Content embeddings for near-duplicate detection, independent of the project's own models.

Each image is squashed to 224 x 224 and passed through an ImageNet-pretrained ResNet50; the 2048-d
global-average-pooled features are L2-normalized, so the dot product of two rows is their cosine
similarity. Unlike pHash, these features still separate scenes in very dark images. A pretrained
model is used on purpose: deriving the split from models trained on that split would be circular.

Output: data/processed/embeddings_resnet50.npz (files, emb as float16)
"""
import argparse
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
import pandas as pd
import torch
from torchvision import models
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.transforms import v2
from tqdm import tqdm

from common import META_DIR, PROCESSED_DIR

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()          # keep the 2048-d pooled features
    model.to(device).eval()
    tf = v2.Compose([v2.Resize((224, 224), antialias=True), v2.ToDtype(torch.float32, scale=True),
                     v2.Normalize(MEAN, STD)])

    files = pd.read_csv(META_DIR / "manifest.csv")["file"].tolist()
    root = PROCESSED_DIR / "short256"
    out = []
    with torch.no_grad():
        for i in tqdm(range(0, len(files), args.batch), desc="ResNet50"):
            x = torch.stack([tf(decode_jpeg(read_file(str(root / f)), mode=ImageReadMode.RGB))
                             for f in files[i:i + args.batch]]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                e = model(x).float()
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy().astype(np.float16))
    emb = np.concatenate(out)
    path = PROCESSED_DIR / "embeddings_resnet50.npz"
    np.savez_compressed(path, files=np.array(files, dtype=object), emb=emb)
    print(f"{emb.shape} embeddings -> {path}")


if __name__ == "__main__":
    main()
