"""E5: a direct test of the pooling-cancellation law. Untrained networks, float64, no downloads.

Setting: three stages (total stride S = 8), circular padding, global average pooling. Stages 1 and 2 use
the binomial blur; only the filter h of the LAST stage changes. Convolution weights are identical across
filters for a given initialisation.

Derivation. Let u be the last stage's signal before filtering (side N, stride S/2 with respect to the
input) and v = h * u. The network output is z = W mean(v[::2, ::2]) + b. For a separable filter with
unit gain and response H = H(pi) at the Nyquist frequency,

    mean(v[::2, ::2]) = ( U(0,0) + H (U(pi,0) + U(0,pi)) + H^2 U(pi,pi) ) / N^2 ,

where U is the discrete Fourier transform of u. A shift of the input by S/2 pixels shifts u by one sample,
which flips the sign of U(pi,0) and U(pi,pi) and leaves the rest. Hence, for every image,

    z(shifted) - z(original) = H * a + H^2 * b ,     a = -2 W U(pi,0) / N^2 ,  b = -2 W U(pi,pi) / N^2 ,

with a and b independent of the filter. Predictions:
  P1  the output is exactly unchanged by a shift of S/2 if and only if H(pi) = 0;
  P2  a and b measured with two filters predict the change for every other filter.

Run:  python e5_last_filter.py --data ../data/cifar10_test.npz --out ../results/e5.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import SmallCNN, load_cifar_test, relative_change  # noqa: E402

FILTERS = {  # name: taps (normalised below)
    "identity [1]": [1.0],
    "[1, 6, 1]": [1.0, 6.0, 1.0],
    "box [1, 1, 1]": [1.0, 1.0, 1.0],
    "Gaussian, sigma 1, 3 taps": [float(np.exp(-0.5)), 1.0, float(np.exp(-0.5))],
    "Gaussian, sigma 1, 5 taps": [float(np.exp(-2.0)), float(np.exp(-0.5)), 1.0, float(np.exp(-0.5)), float(np.exp(-2.0))],
    "box [1, 1] (average pooling)": [1.0, 1.0],
    "binomial [1, 2, 1]": [1.0, 2.0, 1.0],
    "binomial [1, 3, 3, 1]": [1.0, 3.0, 3.0, 1.0],
    "binomial [1, 4, 6, 4, 1]": [1.0, 4.0, 6.0, 4.0, 1.0],
}
REFERENCE = ("identity [1]", "[1, 6, 1]")  # the two filters from which a and b are solved


def nyquist_response(taps):
    t = np.array(taps) / np.sum(taps)
    centre = (len(t) - 1) // 2
    return float(np.sum(t * (-1.0) ** (np.arange(len(t)) - centre)))


def filter_then_subsample(u, taps):
    k = torch.tensor(taps, dtype=u.dtype)
    k = k / k.sum()
    left = (len(taps) - 1) // 2
    right = len(taps) - 1 - left
    k2 = (k[:, None] * k[None, :])[None, None].repeat(u.shape[1], 1, 1, 1)
    v = F.conv2d(F.pad(u, (left, right, left, right), mode="circular"), k2, groups=u.shape[1])
    return v[..., ::2, ::2]


@torch.no_grad()
def outputs(net, x, taps):
    """Network output when the last stage uses the given filter (stages 1 and 2 stay as built)."""
    h = net.stages[1](net.stages[0](x))
    u = F.relu(net.stages[2].conv(h))
    return net.fc(filter_then_subsample(u, taps).mean(dim=(2, 3)))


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
    half = 4  # S / 2 pixels
    rows = {name: {"H_pi": nyquist_response(t), "r_half": [], "r_full": [], "pred_err": []} for name, t in FILTERS.items()}
    h1, h2 = (rows[n]["H_pi"] for n in REFERENCE)

    for seed in range(args.seeds):
        net = SmallCNN("blur", pad_mode="circular", width=16, stages=3, head="gap", seed=seed).double().eval()
        x_half, x_full = torch.roll(x, half, dims=-1), torch.roll(x, 2 * half, dims=-1)
        delta = {}
        for name, taps in FILTERS.items():
            z0 = outputs(net, x, taps)
            zh = outputs(net, x_half, taps)
            delta[name] = zh - z0
            rows[name]["r_half"].append(relative_change(z0, zh, pair))
            rows[name]["r_full"].append(relative_change(z0, outputs(net, x_full, taps), pair))
        # solve  delta = H a + H^2 b  from the two reference filters, then predict the others
        d1, d2 = delta[REFERENCE[0]], delta[REFERENCE[1]]
        b = (d1 / h1 - d2 / h2) / (h1 - h2)
        a = d1 / h1 - h1 * b
        scale = d1.norm(dim=1).mean()
        for name in FILTERS:
            H = rows[name]["H_pi"]
            rows[name]["pred_err"].append(((delta[name] - (H * a + H * H * b)).norm(dim=1).mean() / scale).item())

    print(f"{'last-stage filter':32s} {'H(pi)':>8s} {'r(S/2)':>11s} {'r(S)':>10s} {'prediction error':>18s}")
    out = []
    for name, v in rows.items():
        rh, rf, pe = np.array(v["r_half"]), np.array(v["r_full"]), np.array(v["pred_err"])
        role = "reference" if name in REFERENCE else "predicted"
        out.append({"filter": name, "H_pi": v["H_pi"], "r_half_mean": float(rh.mean()), "r_half_max": float(rh.max()),
                    "r_half_min": float(rh.min()), "r_full_max": float(rf.max()), "prediction_error_max": float(pe.max()),
                    "role": role})
        print(f"{name:32s} {v['H_pi']:8.4f} {rh.mean():11.3e} {rf.max():10.1e} {pe.max():14.1e}  {role}")
    with open(args.out, "w") as f:
        json.dump({"meta": {"n_images": args.n_images, "seeds": args.seeds, "total_stride": 8, "half_shift": half,
                            "reference_filters": list(REFERENCE), "dtype": "float64"}, "rows": out}, f, indent=1)


if __name__ == "__main__":
    main()
