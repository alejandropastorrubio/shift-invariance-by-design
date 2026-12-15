"""Normaliser for the pretrained experiments: mean logit distance between an image and ALL other images.

Why this exists. E3, E4 and E6 first normalised output changes by the distance between image i and
image i-1. The ImageNetV2 sample holds one image per class in class order, so that compared
neighbouring classes, which are often near-synonyms (an independent review found the distance 5% to
17% too small, by a different amount for each network). This script recomputes the normaliser as
the mean distance from each image to every other image of the sample, for every network variant
and reference window used, and analyse.py uses it instead.

Keys written: "<model>/<padding>/<window>" with padding in {native, circular} and window in
{centre, left}; each holds one value per image.

Run:  TORCH_HOME=../checkpoints python -I between_all_pairs.py --images ../data/imagenetv2_1000.npz \
          --out ../results/between_a.npz --device mps
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
from shiftinv import normalise_imagenet, set_circular_padding  # noqa: E402

WINDOWS = {"centre": (16, 16), "left": (16, 0)}  # (y0, x0) of the 224-pixel window


@torch.no_grad()
def logits(model, images, y0, x0, device, batch_size=50):
    out = []
    for start in range(0, len(images), batch_size):
        x = normalise_imagenet(images[start:start + batch_size], device=device)
        out.append(model(x[:, :, y0:y0 + 224, x0:x0 + 224]).cpu().double())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", default=models.NAMES)
    p.add_argument("--device", default="mps")
    p.add_argument("--circular", action="store_true", help="also the circular-padding variants of the CNNs (E4)")
    args = p.parse_args()

    images = torch.from_numpy(np.load(args.images)["images"])
    n, out = len(images), {}
    for name in args.models:
        for padding in ("native", "circular") if args.circular else ("native",):
            if padding == "circular" and name.startswith("vit"):
                continue
            model = models.build(name, pretrained=True).eval()
            if padding == "circular":
                set_circular_padding(model)
            model = model.to(args.device)
            for window, (y0, x0) in WINDOWS.items():
                if padding == "circular" and window != "centre":
                    continue
                z = logits(model, images, y0, x0, args.device)
                d = torch.cdist(z, z)
                out[f"{name}/{padding}/{window}"] = (d.sum(1) / (n - 1)).numpy()
                neighbour = (z - torch.roll(z, 1, dims=0)).norm(dim=1).mean().item()
                print(f"{name}/{padding}/{window}: all-pairs {out[f'{name}/{padding}/{window}'].mean():.3f}, "
                      f"class-neighbour {neighbour:.3f}", flush=True)
            del model
    np.savez(args.out, **out)


if __name__ == "__main__":
    main()
