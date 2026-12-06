"""Extract frozen-backbone features for every tissue tile of every image.

The backbone is never trained. Each 224x224 tile becomes one feature vector;
downstream models (logistic regression, attention-MIL) only see these vectors.
That makes training fast enough for a laptop CPU / Apple MPS.

Backbones:
  resnet50  ImageNet ResNet50 (torchvision), 2048-d. No sign-up needed.
  uni       UNI pathology foundation model (MahmoodLab/UNI on Hugging Face),
            1024-d. Gated: request access on the model page, then
            `huggingface-cli login` before running.
  random    Tiny untrained CNN. Only for smoke-testing the pipeline offline.

Usage:
    python extract_features.py --backbone resnet50
    python extract_features.py --backbone resnet50 --macenko
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from preprocess import StainNormalizer, tissue_tiles

MEAN = {"imagenet": (0.485, 0.456, 0.406)}
STD = {"imagenet": (0.229, 0.224, 0.225)}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_backbone(name: str) -> tuple[torch.nn.Module, int]:
    if name == "resnet50":
        import torchvision

        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()
        return m, 2048
    if name == "uni":
        import timm

        m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True,
                              init_values=1e-5, dynamic_img_size=True)
        return m, 1024
    if name == "random":
        torch.manual_seed(0)
        m = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 7, stride=4), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 64, 5, stride=4), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        )
        return m, 64
    raise ValueError(name)


def to_tensor(tiles: list[np.ndarray]) -> torch.Tensor:
    x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN["imagenet"]).view(1, 3, 1, 1)
    std = torch.tensor(STD["imagenet"]).view(1, 3, 1, 1)
    return (x - mean) / std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=Path("data/breakhis_index.csv"))
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "uni", "random"])
    ap.add_argument("--macenko", action="store_true", help="stain-normalise before tiling")
    ap.add_argument("--reference", type=Path, help="reference image for Macenko "
                    "(default: first benign image in the index)")
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--magnifications", type=int, nargs="*", help="e.g. 40 100 (default: all)")
    ap.add_argument("--limit", type=int, help="only the first N images (quick tests)")
    ap.add_argument("--out-dir", type=Path, default=Path("features"))
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    if args.magnifications:
        df = df[df.magnification.isin(args.magnifications)]
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)

    normalizer = None
    if args.macenko:
        ref = args.reference or Path(df[df.label == 0].path.iloc[0])
        normalizer = StainNormalizer(np.array(Image.open(ref).convert("RGB")))
        print(f"Macenko reference: {ref}")

    device = pick_device()
    model, dim = load_backbone(args.backbone)
    model.eval().to(device)
    print(f"{args.backbone} ({dim}-d) on {device}, {len(df)} images")

    feats, img_idx, coords = [], [], []
    with torch.inference_mode():
        for i, path in enumerate(df.path):
            rgb = np.array(Image.open(path).convert("RGB"))
            if normalizer:
                rgb = normalizer(rgb)
            tiles, xy = tissue_tiles(rgb, args.tile)
            f = model(to_tensor(tiles).to(device)).float().cpu()
            feats.append(f.half())
            img_idx += [i] * len(tiles)
            coords += xy
            if (i + 1) % 200 == 0 or i + 1 == len(df):
                print(f"  {i + 1}/{len(df)} images, {len(img_idx)} tiles")

    if normalizer and normalizer.failures:
        print(f"Macenko fell back to raw colours on {normalizer.failures} images")

    tag = args.backbone + ("_macenko" if args.macenko else "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{tag}.pt"
    torch.save({
        "features": torch.cat(feats),            # (n_tiles, dim) float16
        "image_idx": torch.tensor(img_idx),       # tile -> row of `index`
        "coords": torch.tensor(coords),           # tile top-left (y, x)
        "tile": args.tile,
        "index": df.to_dict("list"),              # the image table, same order
        "backbone": args.backbone,
        "macenko": args.macenko,
    }, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
