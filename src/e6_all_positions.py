"""E6: robustness check of E3. Consistency for every pair of window positions, not one reference window.

E3 compared each shifted window with a single reference window. Here each network sees all 33 windows of
224 pixels that fit horizontally in the 256-pixel image (x0 = 0..32). For every image this gives the
prediction at each position, the top-1 margin, and the distance between the logits of every pair of
positions. Consistency at a shift of d pixels is then averaged over the 33 - d pairs of positions that
are d pixels apart, so no single reference window can cause a pattern.

Run:  TORCH_HOME=../checkpoints python -I e6_all_positions.py --images ../data/imagenetv2_1000.npz \
          --out ../results/e6 --device mps
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
from shiftinv import normalise_imagenet  # noqa: E402

N_POS = 33


@torch.no_grad()
def evaluate(model, images, labels, device, batch_size, axis="horizontal"):
    n = len(images)
    pred = np.zeros((n, N_POS), dtype=np.int16)
    margin = np.zeros((n, N_POS), dtype=np.float32)
    dist = np.zeros((n, N_POS, N_POS), dtype=np.float32)
    z_centre = []
    for start in range(0, n, batch_size):
        sl = slice(start, min(n, start + batch_size))
        x = normalise_imagenet(images[sl], device=device)
        if axis == "horizontal":
            z = torch.stack([model(x[:, :, 16:240, p:p + 224]) for p in range(N_POS)], dim=1)  # (B, P, K)
        else:
            z = torch.stack([model(x[:, :, p:p + 224, 16:240]) for p in range(N_POS)], dim=1)
        top2 = z.topk(2, dim=2).values
        pred[sl] = z.argmax(2).cpu().numpy()
        margin[sl] = (top2[..., 0] - top2[..., 1]).cpu().numpy()
        dist[sl] = torch.cdist(z, z).cpu().numpy()
        z_centre.append(z[:, 16].cpu())
    z_centre = torch.cat(z_centre).double()
    between = (z_centre - torch.roll(z_centre, 1, dims=0)).norm(dim=1).numpy()
    correct = pred == labels.numpy()[:, None]
    return {"pred": pred, "margin": margin, "dist": dist, "between": between, "correct": correct}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True, help="prefix; writes <out>.npz and <out>.json")
    p.add_argument("--models", nargs="+", default=models.NAMES)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--n-images", type=int, default=1000)
    p.add_argument("--axis", choices=["horizontal", "vertical"], default="horizontal",
                   help="direction in which the 224-pixel window slides")
    args = p.parse_args()

    data = np.load(args.images)
    images = torch.from_numpy(data["images"][: args.n_images])
    labels = torch.from_numpy(data["labels"][: args.n_images])
    arrays, runs, t0 = {}, [], time.time()
    for name in args.models:
        t = time.time()
        model = models.build(name, pretrained=True).eval().to(args.device)
        res = evaluate(model, images, labels, args.device, args.batch_size, args.axis)
        for k, v in res.items():
            arrays[f"{name}/{k}"] = v
        agree = lambda d: float(np.mean([(res["pred"][:, a] == res["pred"][:, a + d]).mean() for a in range(N_POS - d)]))  # noqa: E731
        runs.append({"model": name, "accuracy_centre": float(res["correct"][:, 16].mean()), "seconds": time.time() - t,
                     "consistency": {str(d): agree(d) for d in range(1, N_POS)}})
        print(f"{name:14s} acc {runs[-1]['accuracy_centre']:.3f}  " + "  ".join(f"c({d}) {agree(d):.3f}" for d in (1, 8, 15, 16, 17, 24, 32)) +
              f"   {time.time() - t:5.0f} s", flush=True)
        del model
    np.savez_compressed(args.out + ".npz", **arrays)
    with open(args.out + ".json", "w") as f:
        json.dump({"n_images": len(images), "n_positions": N_POS, "device": args.device, "torch": torch.__version__,
                   "axis": args.axis, "images": str(args.images),
                   "seconds": time.time() - t0, "runs": runs}, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
