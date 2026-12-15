"""E7: does the nonlinearity re-create aliasing? Untrained networks, float64, CPU, no downloads.

Setting: the three-stage small CNN of E1 (total stride S = 8, circular padding, global average pooling,
width 16), 500 CIFAR-10 test images, 20 initialisations, horizontal circular shifts d = 0..16. Every stage
is   3x3 convolution -> activation -> filter -> keep every second sample.  For a given seed the convolution
and linear weights are the same in every cell (they are those of SmallCNN(seed=...)).

Factors
  filter      none      plain sub-sampling (control)
              binomial  [1, 2, 1] x [1, 2, 1] / 16, as the "blur" operator of E1 (response 0 at Nyquist)
              ideal     DFT of the circular signal, every coefficient with |k| >= N/4 along either axis set
                        to zero (the Nyquist bin of the new grid included), inverse DFT
  activation  linear (none), relu, gelu, tanh   (same activation after every convolution)
  block "relu_position": ReLU after the convolution of ONE stage only (1, 2 or 3), the others linear.

Predictions (written before the run)
  Notation: y_s is the map after stage s; a circular input shift by d shifts the stage-s input by d / 2^(s-1)
  samples. An integer shift commutes with convolution, pointwise activations, both filters and global
  pooling. A half-sample shift exists only as the band-limited (Fourier phase) shift and only for a signal
  with no energy at or above the Nyquist frequency of its grid; it commutes with convolution and filtering
  (Fourier multipliers) but NOT with a pointwise nonlinearity, which creates harmonics.

  P1 linear + ideal: exact at every d = 1..16. Each sub-sampling of an ideally band-limited signal turns an
     integer shift into a band-limited fractional shift; everything downstream is a Fourier multiplier;
     the global mean reads the DC coefficient, whose phase factor is 1.
  P2 linear + binomial: exact at every d = 1..16 as well. This CONTRADICTS the prediction in the brief
     ("not exact between lattice shifts"). In a linear network frequencies do not mix, so the global mean
     after the last stage only reads the input frequencies that alias onto DC through the three
     sub-samplings; at each stage these are DC and the (pi, 0), (0, pi), (pi, pi) bins, and the separable
     binomial filter is zero at all three. The output is then (product of DC gains) x (input channel means),
     which no circular shift changes. Band-limiting is not needed; a zero at Nyquist suffices, because
     global pooling only needs the DC coefficient, not the whole map, to be shiftable.
  P3 linear + none: exact only at multiples of 8 (the global mean reads input frequencies k = 4m on the
     32-pixel grid, whose phase exp(-2 pi i m d / 8) is 1 only for d = 0 mod 8).
  P4 relu + ideal: exact exactly at d in {4, 8, 12, 16} (multiples of S/2). d odd: stage 2 applies the
     ReLU to a half-sample-shifted signal. d = 2 mod 4: stage 3 does. d = 4 mod 8: stages 1-3 see integer
     shifts; the last sub-sampling produces a band-limited half-sample shift of y_3 and the global mean is
     blind to it (this is the E5 cancellation, the ideal filter has H(pi) = 0). So the ideal filter does
     NOT enlarge the exact set beyond the binomial's; it can only make r smaller in between.
  P5 relu + binomial: {4, 8, 12, 16} (replicates E1 "blur").  relu + none: {8, 16} (replicates E1).
  P6 gelu, tanh: same exact sets as relu for each filter (any pointwise nonlinearity that is not affine
     creates harmonics). Magnitudes in between are not predicted.
  P7 relu_position, ReLU at stage s only, filter ideal or binomial: exact at multiples of 2^(s-1)
     (stage 1: every shift; stage 2: even shifts; stage 3: multiples of 4). With filter none: {8, 16} for
     every s. For the binomial filter the reason is the DC-chain argument of P2 applied after the ReLU.

"Exact" means r < 1e-10 in every initialisation.

Run (from the project folder):
  .venv/bin/python -I src/e7_nonlinearity.py --data data/cifar10_test.npz --out results/e7.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import SmallCNN, binomial, load_cifar_test, relative_change  # noqa: E402

EXACT = 1e-10
ACTS = {"linear": lambda u: u, "relu": F.relu, "gelu": F.gelu, "tanh": torch.tanh}


def ideal_lowpass(u):
    """Zero every DFT coefficient with |k| >= N/4 along either axis (circular signal), keep the rest."""
    h, w = u.shape[-2:]
    kh = torch.fft.fftfreq(h, d=1.0 / h, dtype=u.dtype).abs()
    kw = torch.fft.fftfreq(w, d=1.0 / w, dtype=u.dtype).abs()
    mask = ((kh < h / 4)[:, None] & (kw < w / 4)[None, :]).to(u.dtype)
    return torch.fft.ifft2(torch.fft.fft2(u) * mask).real


FILTERS = {"none": lambda u: u, "binomial": lambda u: binomial(u, "circular"), "ideal": ideal_lowpass}


@torch.no_grad()
def forward(net, x, filt, acts):
    """acts: one activation name per stage."""
    for st, a in zip(net.stages, acts):
        u = FILTERS[filt](ACTS[a](st.conv(x)))
        x = u[..., ::2, ::2]
    return net.fc(x.mean(dim=(2, 3)))


def self_test():
    torch.manual_seed(0)
    u = torch.randn(2, 3, 16, 16, dtype=torch.float64)
    v = ideal_lowpass(u)
    V = torch.fft.fft2(v)
    k = torch.fft.fftfreq(16, d=1 / 16).abs()
    high = (k[:, None] >= 4) | (k[None, :] >= 4)
    assert V[..., high].abs().max() < 1e-12, "ideal filter leaks"
    assert torch.allclose(ideal_lowpass(v), v, atol=1e-12), "ideal filter not idempotent"
    # integer-shift equivariance of the filter and band-limited half-sample shift after sub-sampling
    assert torch.allclose(ideal_lowpass(torch.roll(u, 1, -1)), torch.roll(v, 1, -1), atol=1e-12)
    # weights identical to E1's networks
    net = SmallCNN("blur", seed=3).double()
    x = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    assert torch.allclose(forward(net, x, "binomial", ["relu"] * 3), net(x), atol=1e-12), "binomial+relu != E1 blur"


def exact_set(r, shifts):
    r = np.asarray(r)
    return [d for j, d in enumerate(shifts) if d > 0 and r[:, j].max() < EXACT]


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
    self_test()
    x = load_cifar_test(args.data, args.n_images)
    pair = torch.roll(torch.arange(len(x)), 1)
    shifts = list(range(args.max_shift + 1))
    xs = [torch.roll(x, d, dims=-1) for d in shifts]

    every = [d for d in shifts if d > 0]
    pred = {"none": [8, 16], "binomial": [4, 8, 12, 16], "ideal": [4, 8, 12, 16]}
    plan = []
    for act in ACTS:
        for filt in FILTERS:
            if act == "linear":
                predicted = [8, 16] if filt == "none" else every
            else:
                predicted = pred[filt]
            plan.append(("design", filt, act, [act] * 3, predicted))
    for s in (1, 2, 3):
        for filt in FILTERS:
            acts = ["relu" if i == s - 1 else "linear" for i in range(3)]
            predicted = [8, 16] if filt == "none" else [d for d in every if d % 2 ** (s - 1) == 0]
            plan.append(("relu_position", filt, f"relu at stage {s} only", acts, predicted))

    nets = [SmallCNN("blur", seed=s).double().eval() for s in range(args.seeds)]
    cells, t0 = [], time.time()
    for block, filt, label, acts, predicted in plan:
        t = time.time()
        r = []
        for net in nets:
            z0 = forward(net, xs[0], filt, acts)
            r.append([relative_change(z0, forward(net, xd, filt, acts), pair) for xd in xs])
        r = np.array(r)
        found = exact_set(r, shifts)
        cells.append({"block": block, "filter": filt, "activation": label, "acts_per_stage": acts,
                      "r": r.tolist(), "r_mean": r.mean(0).tolist(), "r_max": r.max(0).tolist(),
                      "exact_shifts": found, "predicted_exact_shifts": predicted, "prediction_held": found == predicted})
        print(f"{block:13s} {filt:8s} {label:24s} exact={found}  predicted={predicted}  "
              f"held={found == predicted}  r(1)={r[:, 1].mean():.2e}  r(2)={r[:, 2].mean():.2e}  "
              f"r(4)max={r[:, 4].max():.1e}  [{time.time() - t:.1f} s]", flush=True)

    meta = {"n_images": args.n_images, "seeds": args.seeds, "shifts": shifts, "total_stride": 8, "width": 16,
            "dtype": "float64", "threads": args.threads, "exact_threshold": EXACT, "torch": torch.__version__,
            "seconds": time.time() - t0}
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "cells": cells}, f)
    print(f"done in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
