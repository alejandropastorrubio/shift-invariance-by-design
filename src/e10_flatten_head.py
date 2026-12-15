"""E10: the down-sampling operators with LeNet's kind of classifier (flatten, then a linear layer).

LeNet-5 has no global pooling: its last feature map is flattened into fully connected layers. With
such a classifier no shift can be exactly invariant (E1 control), so the question becomes one of
degree: at identical weights, does average pooling still change the output less than max pooling?
Untrained three-stage CNN (total stride 8, circular padding), float64, no downloads.

Run:  python e10_flatten_head.py --data ../data/cifar10_test.npz --out ../results/e10.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import SmallCNN, load_cifar_test, relative_change  # noqa: E402

KINDS = ["stride", "max", "maxblur", "avg", "blur"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-images", type=int, default=500)
    p.add_argument("--seeds", type=int, default=20)
    args = p.parse_args()
    torch.set_num_threads(6)
    x = load_cifar_test(args.data, args.n_images)
    pair = torch.roll(torch.arange(len(x)), 1)
    shifts = list(range(1, 17))
    out = {}
    for kind in KINDS:
        r = []
        for seed in range(args.seeds):
            net = SmallCNN(kind, pad_mode="circular", width=16, stages=3, head="flatten", seed=seed).double().eval()
            with torch.no_grad():
                z0 = net(x)
                r.append([relative_change(z0, net(torch.roll(x, d, dims=-1)), pair) for d in shifts])
        out[kind] = r
        a = np.array(r)
        print(f"{kind:8s} r(1) {a[:, 0].mean():.3f}  r(4) {a[:, 3].mean():.3f}  r(8) {a[:, 7].mean():.3f}  smallest r {a.min():.3f}")
    ratio = np.array(out["max"])[:, 0] / np.array(out["avg"])[:, 0]
    print(f"r(1), max / avg, paired over seeds: {ratio.mean():.2f} (min {ratio.min():.2f}, max {ratio.max():.2f}); avg lower in {(ratio > 1).sum()} of {len(ratio)}")
    json.dump({"meta": {"n_images": args.n_images, "seeds": args.seeds, "shifts": shifts, "head": "flatten", "total_stride": 8},
               "r": out}, open(args.out, "w"))


if __name__ == "__main__":
    main()
