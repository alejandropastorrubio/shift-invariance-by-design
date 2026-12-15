"""E1: shift invariance of untrained CNNs as a function of the down-sampling operator.

No training, no downloads. For each random initialisation the same convolution weights are used with
six down-sampling operators, so differences between operators cannot come from the weights.

Blocks of runs (all on CIFAR-10 test images, horizontal circular shifts of 0..16 pixels):
  main     3 stages (total stride 8), global average pooling, circular and zero padding, six operators
  strides  1, 2 and 4 stages (total stride 2, 4, 16), circular padding: does the invariant lattice follow S?
  flatten  3 stages, circular padding, flatten instead of global average pooling: is pooling needed?
  width    twice the width, fewer initialisations: robustness check

Run:  python e1_untrained_small.py --data ../data/cifar10_test.npz --out ../results/e1.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import KINDS, SmallCNN, aliasing_fraction, load_cifar_test, relative_change  # noqa: E402


def self_test():
    """The stride-1 formulation must equal the usual layers, and weights must not depend on the operator."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    ref = SmallCNN("none", seed=3).double()
    for kind in KINDS:
        net = SmallCNN(kind, seed=3).double()
        for a, b in zip(net.stages, ref.stages):
            assert torch.equal(a.conv.weight, b.conv.weight), "weights differ between operators"
    for pad_mode in ("circular", "zeros"):
        net = SmallCNN("stride", pad_mode=pad_mode, stages=1, seed=1).double()
        conv = nn.Conv2d(3, 16, 3, stride=2, padding=1, padding_mode=pad_mode).double()
        conv.load_state_dict(net.stages[0].conv.state_dict())
        assert torch.allclose(net.stages[0](x), torch.relu(conv(x)), atol=1e-12)
        for kind, layer in (("max", nn.MaxPool2d(2)), ("avg", nn.AvgPool2d(2))):
            net = SmallCNN(kind, pad_mode=pad_mode, stages=1, seed=1).double()
            assert torch.allclose(net.stages[0](x), layer(torch.relu(net.stages[0].conv(x))), atol=1e-12)


@torch.no_grad()
def run_config(x, pair, shifts, kind, pad_mode, width, stages, head, seeds, with_aliasing):
    r, agree, alias = [], [], []
    for seed in seeds:
        net = SmallCNN(kind, pad_mode=pad_mode, width=width, stages=stages, head=head, seed=seed).double().eval()
        if with_aliasing and kind != "none":
            z0, presub = net(x, return_presub=True)
            alias.append([aliasing_fraction(u) for u in presub])
        else:
            z0 = net(x)
        rs, ags = [], []
        for d in shifts:
            zd = net(torch.roll(x, shifts=d, dims=-1))
            rs.append(relative_change(z0, zd, pair))
            ags.append((zd.argmax(1) == z0.argmax(1)).double().mean().item())
        r.append(rs)
        agree.append(ags)
    out = {"kind": kind, "pad": pad_mode, "width": width, "stages": stages, "head": head,
           "total_stride": 1 if kind == "none" else 2**stages, "seeds": list(seeds), "r": r, "agree": agree}
    if alias:
        out["aliasing_fraction_per_stage"] = alias
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-images", type=int, default=500)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--max-shift", type=int, default=16)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    self_test()
    x = load_cifar_test(args.data, args.n_images)
    pair = torch.roll(torch.arange(len(x)), 1)
    shifts = list(range(args.max_shift + 1))
    seeds = range(args.seeds)

    plan = []
    for pad_mode in ("circular", "zeros"):
        for kind in KINDS:
            plan.append(("main", dict(kind=kind, pad_mode=pad_mode, width=16, stages=3, head="gap", seeds=seeds,
                                      with_aliasing=(pad_mode == "circular"))))
    for stages in (1, 2, 4):
        for kind in ("stride", "max", "avg"):
            plan.append(("strides", dict(kind=kind, pad_mode="circular", width=16, stages=stages, head="gap",
                                         seeds=seeds, with_aliasing=False)))
    for kind in ("none", "stride"):
        plan.append(("flatten", dict(kind=kind, pad_mode="circular", width=16, stages=3, head="flatten",
                                     seeds=seeds, with_aliasing=False)))
    for kind in ("stride", "max", "avg", "blur"):
        plan.append(("width", dict(kind=kind, pad_mode="circular", width=32, stages=3, head="gap",
                                   seeds=range(min(10, args.seeds)), with_aliasing=False)))

    runs, t0 = [], time.time()
    for block, cfg in plan:
        t = time.time()
        res = run_config(x, pair, shifts, **cfg)
        res["block"] = block
        runs.append(res)
        r1 = np.array(res["r"])[:, 1]
        print(f"{block:8s} {cfg['kind']:8s} pad={cfg['pad_mode']:8s} stages={cfg['stages']} head={cfg['head']:7s} "
              f"width={cfg['width']:2d}  r(1) = {r1.mean():.3e} +- {r1.std(ddof=1):.1e}   {time.time() - t:5.1f} s",
              flush=True)

    meta = {"n_images": args.n_images, "shifts": shifts, "dtype": "float64", "torch": torch.__version__,
            "seconds": time.time() - t0, "data": "CIFAR-10 test images, first n, standardised per channel"}
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "runs": runs}, f)
    print(f"done in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
