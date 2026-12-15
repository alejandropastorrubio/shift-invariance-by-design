"""E3 and E4: shift consistency of public pretrained ImageNet checkpoints. Inference only.

For every model the same 1,000 ImageNetV2 images are used (one per class, 256 x 256 after resizing).
Two kinds of shift of the 224 x 224 input are measured:
  circular  the centre window is rolled horizontally by d pixels; no new image content appears
  crop      the window slides d pixels to the right inside the 256-pixel-wide image; content enters on
            one side and leaves on the other, as in an ordinary translation
E3 uses each network as released ("native" padding). E4 repeats the circular shifts after replacing all
zero and reflection padding of the CNNs by circular padding, which removes border effects and leaves
sub-sampling as the only reason for a change.

Per image and shift the script stores: whether the top-1 class agrees with the unshifted image, the
norm of the change in the logits, and whether the prediction is correct.

Run:  TORCH_HOME=../checkpoints python -I e3_pretrained.py --images ../data/imagenetv2_1000.npz \
          --out ../results/e3 --device mps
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
from shiftinv import normalise_imagenet, set_circular_padding  # noqa: E402

D_CIRC = [1, 2, 3, 4, 6, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 64]
D_CROP = [1, 2, 3, 4, 6, 8, 12, 15, 16, 17, 24, 31, 32]


def windows(batch_uint8, condition, shifts, dtype, device):
    """Yield (d, input) with d = 0 first. batch_uint8: (B, 3, 256, 256)."""
    x = normalise_imagenet(batch_uint8, dtype=dtype, device=device)
    if condition == "circular":
        base = x[:, :, 16:240, 16:240]
        yield 0, base
        for d in shifts:
            yield d, torch.roll(base, shifts=d, dims=-1)
    else:
        for d in [0] + list(shifts):
            yield d, x[:, :, 16:240, d:d + 224]


@torch.no_grad()
def evaluate(model, images, labels, condition, shifts, dtype, device, batch_size):
    n = len(images)
    agree = np.zeros((len(shifts), n), dtype=bool)
    change = np.zeros((len(shifts), n), dtype=np.float64)
    correct = np.zeros((len(shifts) + 1, n), dtype=bool)
    z_base = []
    for start in range(0, n, batch_size):
        sl = slice(start, min(n, start + batch_size))
        z0 = None
        for j, (d, inp) in enumerate(windows(images[sl], condition, shifts, dtype, device)):
            z = model(inp).cpu().double()
            correct[j, sl] = (z.argmax(1) == labels[sl]).numpy()
            if j == 0:
                z0 = z
                z_base.append(z)
            else:
                agree[j - 1, sl] = (z.argmax(1) == z0.argmax(1)).numpy()
                change[j - 1, sl] = (z - z0).norm(dim=1).numpy()
    z_base = torch.cat(z_base)
    between = (z_base - torch.roll(z_base, 1, dims=0)).norm(dim=1).numpy()
    return {"agree": agree, "change": change, "correct": correct, "between": between}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True, help="prefix; writes <out>.npz and <out>.json")
    p.add_argument("--models", nargs="+", default=models.NAMES)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--n-images", type=int, default=1000)
    p.add_argument("--exact-images", type=int, default=8, help="images for the float64 exactness check (E4)")
    args = p.parse_args()

    data = np.load(args.images)
    images = torch.from_numpy(data["images"][: args.n_images])
    labels = torch.from_numpy(data["labels"][: args.n_images])
    arrays, summary, t0 = {}, {"shifts_circular": D_CIRC, "shifts_crop": D_CROP, "n_images": len(images),
                               "device": args.device, "torch": torch.__version__, "runs": []}, time.time()

    for name in args.models:
        for padding in ("native", "circular"):
            if padding == "circular" and name.startswith("vit"):
                continue  # a Vision Transformer has no padding to replace
            model = models.build(name, pretrained=True).eval()
            changed = set_circular_padding(model) if padding == "circular" else 0
            model = model.to(args.device)
            for condition, shifts in (("circular", D_CIRC), ("crop", D_CROP)):
                if padding == "circular" and condition == "crop":
                    continue
                t = time.time()
                res = evaluate(model, images, labels, condition, shifts, torch.float32, args.device, args.batch_size)
                key = f"{name}/{padding}/{condition}"
                for k, v in res.items():
                    arrays[f"{key}/{k}"] = v
                r = res["change"].mean(1) / res["between"].mean()
                run = {"model": name, "padding": padding, "condition": condition, "modules_changed": changed,
                       "accuracy_unshifted": float(res["correct"][0].mean()),
                       "consistency": res["agree"].mean(1).tolist(), "r": r.tolist(), "seconds": time.time() - t}
                summary["runs"].append(run)
                c = dict(zip(shifts, run["consistency"]))
                print(f"{key:36s} acc {run['accuracy_unshifted']:.3f}  c(1) {c[1]:.3f}  c(8) {c[8]:.3f}  "
                      f"c(16) {c[16]:.3f}  c(32) {c[32]:.3f}  r(1) {r[0]:.3f}  r(32) {r[shifts.index(32)]:.2e}  "
                      f"{time.time() - t:5.0f} s", flush=True)

            # E4 exactness in float64 on the CPU: with circular padding, are lattice shifts exactly invariant?
            if padding == "circular" and args.exact_images > 0:
                m64 = model.to("cpu").double()
                sub = images[:: max(1, len(images) // args.exact_images)][: args.exact_images]
                with torch.no_grad():
                    x = normalise_imagenet(sub, dtype=torch.float64)[:, :, 16:240, 16:240]
                    z0 = m64(x)
                    between = (z0 - torch.roll(z0, 1, dims=0)).norm(dim=1).mean()
                    exact = {d: ((m64(torch.roll(x, d, dims=-1)) - z0).norm(dim=1).mean() / between).item()
                             for d in (1, 16, 31, 32, 33, 64)}
                summary["runs"].append({"model": name, "padding": padding, "condition": "circular_float64",
                                        "n_images": len(sub), "r": exact})
                print(f"{name}/circular float64 check: " + "  ".join(f"r({d}) {v:.2e}" for d, v in exact.items()),
                      flush=True)
            del model

    summary["seconds"] = time.time() - t0
    np.savez_compressed(args.out + ".npz", **arrays)
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
