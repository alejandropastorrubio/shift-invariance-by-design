"""E2: the same question as E1 for standard architectures with random weights, at 224 x 224 pixels.

Nothing is trained and no checkpoint is loaded. Each network is built with torchvision's own
initialisation and evaluated in float64 on the CPU, so that exact invariance shows as about 1e-15.
The output is the pooled feature vector (ResNet-50: after global average pooling; ViT-B/16: the class
token), because torchvision initialises the ViT classification head to zero.

Variants:
  resnet50 / native      zero padding, as released                       total stride 32
  resnet50 / circular    every padding replaced by circular padding
  vit_b_16 / native      learned-position embedding at its random initial value, patch size 16
  vit_b_16 / no_position position embedding set to zero: the encoder is then a function of the set of patches

Run:  python -I e2_untrained_standard.py --images ../data/imagenetv2_1000.npz --out ../results/e2.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import normalise_imagenet, relative_change, set_circular_padding  # noqa: E402

SHIFTS = [1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 48, 64]


def build(arch, variant, seed):
    torch.manual_seed(seed)
    if arch == "resnet50":
        m = tvm.resnet50(weights=None)
        m.fc = nn.Identity()
        if variant == "circular":
            set_circular_padding(m)
    else:
        m = tvm.vit_b_16(weights=None)
        m.heads = nn.Identity()
        if variant == "no_position":
            with torch.no_grad():
                m.encoder.pos_embedding.zero_()
    return m.double().eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-images", type=int, default=16)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    data = np.load(args.images)
    idx = np.linspace(0, len(data["images"]) - 1, args.n_images).round().astype(int)
    x = normalise_imagenet(torch.from_numpy(data["images"][idx]), dtype=torch.float64)[:, :, 16:240, 16:240]
    pair = torch.roll(torch.arange(len(x)), 1)

    runs, t0 = [], time.time()
    for arch, variants in (("resnet50", ("native", "circular")), ("vit_b_16", ("native", "no_position"))):
        for variant in variants:
            r = []
            for seed in range(args.seeds):
                model = build(arch, variant, seed)
                with torch.no_grad():
                    z0 = model(x)
                    r.append([relative_change(z0, model(torch.roll(x, d, dims=-1)), pair) for d in SHIFTS])
            r = np.array(r)
            runs.append({"arch": arch, "variant": variant, "r": r.tolist()})
            print(f"{arch:9s} {variant:12s} " + "  ".join(f"r({d})={r[:, j].mean():.1e}" for j, d in enumerate(SHIFTS)),
                  f" [{time.time() - t0:.0f} s]", flush=True)

    with open(args.out, "w") as f:
        json.dump({"meta": {"shifts": SHIFTS, "n_images": args.n_images, "seeds": args.seeds, "dtype": "float64",
                            "image_index": idx.tolist(), "seconds": time.time() - t0}, "runs": runs}, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
