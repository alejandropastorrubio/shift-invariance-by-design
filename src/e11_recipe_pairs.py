"""E11: does the recipe result of H3 and H7 hold beyond one pair of checkpoints? Inference only.

E6 compared one ResNet-50 trained with torchvision's original recipe (V1) against one trained with its
new recipe (V2). One checkpoint per recipe cannot separate the recipe from that particular training
run. E11 repeats the E6 protocol, unchanged, on four more architectures for which torchvision
publishes both checkpoints: ResNet-101, ResNeXt-50 32x4d, Wide ResNet-50-2 and MobileNetV2.
Same 1,000 ImageNetV2 images, same 33 window positions, same metrics, same bootstrap.

Rules, written before any of the eight new checkpoints was loaded (14 Dec 2026). Each is applied per
architecture to "new recipe minus original recipe", paired over images, with a 95% bootstrap interval
over images (2,000 resamples):
  P1  (H3, recipe arm)  mean consistency over shifts of 1 to 8 pixels rises.
                        Replicated in a pair if the interval of the difference lies above zero.
  P2  (H7)              the logits do not move less: r(1) does not fall.
                        Replicated if the lower bound of the difference is at least zero.
  P3  (H7)              the top-1 margin, in units of the between-image distance, rises.
                        Replicated if the interval of the difference lies above zero.
  P4  (margin bound)    no flip between neighbouring windows has margin > sqrt(2) x logit change.
                        This is a theorem, so one violation in any network means a bug.
Verdict fixed in advance: the ResNet-50 result counts as replicated if P1 to P3 hold in at least three
of the four new pairs, and as general across the tested CNNs only if they hold in all four.
Expected weakest case, also stated in advance: MobileNetV2, whose V2 checkpoint uses a modified recipe
and gains only 0.3 points of ImageNet accuracy (the other three gain 3.1 to 4.5 points).
Not tested here: the anti-aliasing arm of H3 and H7, because no anti-aliased counterpart of these four
architectures is used. That arm rests on ResNet-50 alone.
The 16-pixel bump (H5) is reported for description, without a rule.

Per network the script also stores the all-pairs normaliser of between_all_pairs.py (centre window) and
compares the logits of 8 images on the chosen device with a float64 CPU run.

Run:  TORCH_HOME=../checkpoints python -I e11_recipe_pairs.py --images ../data/imagenetv2_1000.npz \
          --out ../results/e11 --device mps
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
from between_all_pairs import logits  # noqa: E402
from e6_all_positions import N_POS, evaluate  # noqa: E402
from shiftinv import normalise_imagenet  # noqa: E402


@torch.no_grad()
def device_check(model, images, device, n=8):
    """Largest logit difference between the device run and a float64 CPU run, relative to the logit spread."""
    sub = images[:: max(1, len(images) // n)][:n]
    z_dev = model(normalise_imagenet(sub, device=device)[:, :, 16:240, 16:240]).cpu().double()
    m64 = model.to("cpu").double()
    z_cpu = m64(normalise_imagenet(sub, dtype=torch.float64)[:, :, 16:240, 16:240])
    model.float().to(device)
    return float((z_dev - z_cpu).abs().max() / z_cpu.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True, help="prefix; writes <out>.npz and <out>.json")
    p.add_argument("--models", nargs="+", default=models.EXTRA_NAMES)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--n-images", type=int, default=1000)
    args = p.parse_args()

    data = np.load(args.images)
    images = torch.from_numpy(data["images"][: args.n_images])
    labels = torch.from_numpy(data["labels"][: args.n_images])
    n = len(images)
    arrays, runs, t0 = {}, [], time.time()
    for name in args.models:
        t = time.time()
        model = models.build(name, pretrained=True).eval().to(args.device)
        res = evaluate(model, images, labels, args.device, args.batch_size)
        z = logits(model, images, 16, 16, args.device)  # centre window, as in between_all_pairs.py
        res["between_all"] = (torch.cdist(z, z).sum(1) / (n - 1)).numpy()
        check = device_check(model, images, args.device)
        for k, v in res.items():
            arrays[f"{name}/{k}"] = v
        agree = lambda d: float(np.mean([(res["pred"][:, a] == res["pred"][:, a + d]).mean() for a in range(N_POS - d)]))  # noqa: E731
        runs.append({"model": name, "accuracy_centre": float(res["correct"][:, 16].mean()), "seconds": time.time() - t,
                     "device_vs_cpu_float64": check, "between_all_mean": float(res["between_all"].mean()),
                     "consistency": {str(d): agree(d) for d in range(1, N_POS)}})
        print(f"{name:20s} acc {runs[-1]['accuracy_centre']:.3f}  " + "  ".join(f"c({d}) {agree(d):.3f}" for d in (1, 8, 16, 24, 32)) +
              f"  device check {check:.1e}   {time.time() - t:5.0f} s", flush=True)
        del model
        # written after every network, so an interrupted run keeps what is finished
        np.savez_compressed(args.out + ".npz", **arrays)
        with open(args.out + ".json", "w") as f:
            json.dump({"n_images": n, "n_positions": N_POS, "device": args.device, "torch": torch.__version__,
                       "axis": "horizontal", "images": str(args.images), "seconds": time.time() - t0, "runs": runs}, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
