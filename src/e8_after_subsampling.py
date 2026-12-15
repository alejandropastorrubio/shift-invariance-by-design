"""E8: the boundary of the pooling-cancellation law (E5). Untrained networks, float64, CPU, no downloads.

Known (E1, E5): if the last down-sampling is a filter with zero response at Nyquist (average pooling,
binomial blur) followed DIRECTLY by global average pooling, the network is exactly invariant at shifts of
S/2 = 4 pixels as well as at multiples of S = 8.

Here k extra layers sit between the last sub-sampling and the global average pooling, at the final
resolution (4 x 4 for 32-pixel inputs, 64 channels):
  k = 0                          the E1 network
  k = 1, 2  conv + ReLU          3x3 convolution, circular padding, ReLU
  k = 1, 2  conv, linear         the same convolutions without the ReLU
  k = 1     conv, linear, zeros  control: the same convolution with zero padding
Base networks: SmallCNN kind "avg" and kind "blur" (three stages, circular padding, width 16), 500 CIFAR-10
test images, 20 initialisations, circular horizontal shifts 0..16. The three stages and the linear head are
those of SmallCNN(seed); the extra convolutions are He-initialised from a separate generator (seed 10000 +
seed), so every variant of a seed uses identical weights.

Predictions (written before the run). y = map after the last sub-sampling, y' = the same for the input
shifted by 4. y' is NOT a shift of y (the filter is not band-limiting); only its mean is unchanged, because
mean(v[::2, ::2]) reads DC plus the three Nyquist bins of v, and the filter zeroes those bins (E5).
  Q1 k = 0: exact at {4, 8, 12, 16}.
  Q2 conv + ReLU, k = 1 or 2: exact only at {8, 16}. The ReLU makes the mean depend on y' beyond its mean.
  Q3 conv, linear (circular padding), k = 1 or 2: exact at {4, 8, 12, 16}: the cancellation SURVIVES.
     A circular convolution maps the mean of its input to (DC gain matrix) x (mean), where the DC gain is
     the sum of the kernel taps, so mean(conv(y')) = G mean(y') = G mean(y) = mean(conv(y)). By induction
     any stack of linear, shift-equivariant layers with circular padding (no stride) keeps it.
  Q4 conv, linear, zero padding (control): exact nowhere in 1..16. Zero padding makes the mean of the
     output depend on the border rows and columns, and a circular shift of the input by 8 rolls the 4 x 4
     map by one column, so even lattice shifts change the border.

"Exact" means r < 1e-10 in every initialisation.

Run (from the project folder):
  .venv/bin/python -I src/e8_after_subsampling.py --data data/cifar10_test.npz --out results/e8.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import SmallCNN, load_cifar_test, relative_change  # noqa: E402

EXACT = 1e-10
VARIANTS = [  # name, k, relu, padding
    ("k=0", 0, False, "circular"),
    ("k=1 conv+ReLU", 1, True, "circular"),
    ("k=2 conv+ReLU", 2, True, "circular"),
    ("k=1 conv, linear", 1, False, "circular"),
    ("k=2 conv, linear", 2, False, "circular"),
    ("k=1 conv, linear, zero padding", 1, False, "zeros"),
]
PREDICTED = {"k=0": [4, 8, 12, 16], "k=1 conv+ReLU": [8, 16], "k=2 conv+ReLU": [8, 16],
             "k=1 conv, linear": [4, 8, 12, 16], "k=2 conv, linear": [4, 8, 12, 16],
             "k=1 conv, linear, zero padding": []}


def extra_weights(channels, seed, n=2):
    g = torch.Generator().manual_seed(10_000 + seed)
    ws = []
    for _ in range(n):
        w = torch.empty(channels, channels, 3, 3)
        nn.init.kaiming_normal_(w, nonlinearity="relu", generator=g)
        ws.append(w.double())
    return ws


@torch.no_grad()
def forward(net, ws, x, k, relu, padding):
    for st in net.stages:
        x = st(x)
    for w in ws[:k]:
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular" if padding == "circular" else "constant"), w)
        if relu:
            x = F.relu(x)
    return net.fc(x.mean(dim=(2, 3)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-images", type=int, default=500)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--max-shift", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    x = load_cifar_test(args.data, args.n_images)
    pair = torch.roll(torch.arange(len(x)), 1)
    shifts = list(range(args.max_shift + 1))
    xs = [torch.roll(x, d, dims=-1) for d in shifts]

    # self-test: k = 0 equals the E1 network
    net = SmallCNN("avg", seed=0).double().eval()
    assert torch.allclose(forward(net, extra_weights(64, 0), xs[0][:8], 0, False, "circular"), net(xs[0][:8]), atol=1e-12)

    cells, t0 = [], time.time()
    for kind in ("avg", "blur"):
        nets = [SmallCNN(kind, seed=s).double().eval() for s in range(args.seeds)]
        wss = [extra_weights(nets[0].fc.in_features, s) for s in range(args.seeds)]
        for name, k, relu, padding in VARIANTS:
            t = time.time()
            r = []
            for net, ws in zip(nets, wss):
                z0 = forward(net, ws, xs[0], k, relu, padding)
                r.append([relative_change(z0, forward(net, ws, xd, k, relu, padding), pair) for xd in xs])
            r = np.array(r)
            found = [d for j, d in enumerate(shifts) if d > 0 and r[:, j].max() < EXACT]
            cells.append({"kind": kind, "variant": name, "k": k, "relu": relu, "padding": padding, "r": r.tolist(),
                          "r_mean": r.mean(0).tolist(), "r_max": r.max(0).tolist(), "exact_shifts": found,
                          "predicted_exact_shifts": PREDICTED[name], "prediction_held": found == PREDICTED[name]})
            print(f"{kind:5s} {name:32s} exact={found} predicted={PREDICTED[name]} held={found == PREDICTED[name]}  "
                  f"r(4) mean={r[:, 4].mean():.2e} max={r[:, 4].max():.1e}  r(1)={r[:, 1].mean():.2e}  "
                  f"r(8)max={r[:, 8].max():.1e}  [{time.time() - t:.1f} s]", flush=True)

    meta = {"n_images": args.n_images, "seeds": args.seeds, "shifts": shifts, "total_stride": 8, "width": 16,
            "final_map": "4 x 4, 64 channels", "extra_conv_generator_seed": "10000 + seed", "dtype": "float64",
            "threads": args.threads, "exact_threshold": EXACT, "torch": torch.__version__, "seconds": time.time() - t0}
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "cells": cells}, f)
    print(f"done in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
