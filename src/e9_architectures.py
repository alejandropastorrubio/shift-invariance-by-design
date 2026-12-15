"""E9: does the stride-lattice law hold across standard architectures? Random weights, float64, CPU, no downloads.

Every network is built by torchvision with weights=None (its own random initialisation after
torch.manual_seed(seed)), put in eval mode and float64. Every zero padding is replaced by circular padding.
The output is the feature vector the classifier receives (the last Linear layer replaced by Identity).
8 ImageNetV2 images (centre 224 x 224 window of the 256-pixel images, as in E2), 3 initialisations, circular
horizontal shifts d in {1, 2, 4, 8, 16, 31, 32, 33, 64}. "Exact" means r < 1e-10 in every initialisation.

Padding conversion. shiftinv.set_circular_padding handles Conv2d (any padding, including non-square
kernels) and MaxPool2d with padding, but it ignores ceil_mode: GoogLeNet and SqueezeNet use
MaxPool2d(3, stride 2, padding 0, ceil_mode=True), whose last window hangs over the border. Replaced by
CircularPool below, which pads circularly on the right so that the window count equals the ceil-mode count
(the overhanging window then wraps around instead of being truncated). It also handles AvgPool2d with
padding and non-ceil pools; no network here has an AvgPool2d with padding. GoogLeNet is run with both
versions to show the difference.

Things that do NOT break the law (checked in the code or argued): batch normalisation in eval mode and
LayerNorm2d are pointwise affine maps or act per position; stochastic depth and dropout are identities in
eval mode; layer scale is a per-channel scale; squeeze-and-excitation takes a global mean inside the
network, which a whole-sample circular permutation of the map does not change; depthwise and grouped
convolutions are convolutions. Non-overlapping unpadded convolutions (ConvNeXt stem 4x4 stride 4, 2x2
stride 2 down-sampling) tile the circle when the map side is a multiple of the stride.

Predictions (written before the run). Nominal total stride S in brackets.
  global pooling, every map side a multiple of the strides, circular padding throughout:
    resnet18 [32], resnet50 [32], densenet121 [32], mobilenet_v2 [32], efficientnet_b0 [32],
    convnext_tiny [32], regnet_y_400mf [32], shufflenet_v2_x1_0 [32], mnasnet0_5 [32],
    vgg11_bn with global average pooling instead of the 7x7 flatten [32], googlenet with CircularPool [32]
      -> exact at {32, 64} and at no other tested shift. DenseNet's last down-sampling is a 2x2 average pool
         (H(pi) = 0), but a dense block, a batch norm and a ReLU follow it before the global pooling, so by
         E8 the S/2 = 16 cancellation should NOT appear.
  vgg11_bn as released [32]: the classifier input is the flattened 7 x 7 map (AdaptiveAvgPool2d((7, 7)) is
      the identity at 224 pixels). A shift by 32 rolls that map by one column, which permutes the vector
      entries: exact nowhere (a roll by 224 would be needed).
  googlenet with shiftinv only [32]: the ceil-mode pools become valid pools (112 -> 55 instead of 56), the
      map no longer tiles the circle: exact nowhere.
  squeezenet1_1 [16], global pooling of the last feature map: its first layer is an unpadded 3x3 stride-2
      convolution (224 -> 111), so the map sides stop being multiples of 2 after the stem: exact nowhere.
  alexnet [32], flatten of the 6 x 6 map and also with global pooling: 11x11 stride-4 convolution with
      padding 2 (224 -> 55) and valid 3x3 stride-2 max pools: the maps do not tile the circle: exact nowhere.

Run (from the project folder; 108 s on 6 CPU threads of an Apple M5, 13 Dec 2026):
  .venv/bin/python -I src/e9_architectures.py --images data/imagenetv2_1000.npz --out results/e9.json
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import normalise_imagenet, relative_change, set_circular_padding  # noqa: E402

SHIFTS = [1, 2, 4, 8, 16, 31, 32, 33, 64]
EXACT = 1e-10
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class CircularPool(nn.Module):
    """Max or average pooling on the circle. Output length = that of the original layer (floor or ceil mode);
    the windows that the original layer truncates at the border wrap around instead."""

    def __init__(self, kind, k, s, p, ceil):
        super().__init__()
        self.kind, self.k, self.s, self.p, self.ceil = kind, k, s, p, ceil

    def _extra(self, n):
        k, s, p = self.k, self.s, self.p
        span = n + 2 * p - k
        n_out = (math.ceil(span / s) if self.ceil else span // s) + 1
        if self.ceil and (n_out - 1) * s >= n + p:  # PyTorch: last window must start inside input or left pad
            n_out -= 1
        if s == 1 and p == 0 and k > 1:  # size-preserving dense pool
            n_out = n
        return max(0, (n_out - 1) * s + k - (n + 2 * p))

    def forward(self, x):
        eh, ew = self._extra(x.shape[-2]), self._extra(x.shape[-1])
        p = self.p
        if p or eh or ew:
            x = F.pad(x, (p, p + ew, p, p + eh), mode="circular")
        pool = F.max_pool2d if self.kind == "max" else F.avg_pool2d
        return pool(x, self.k, self.s)


def _int(v):
    return v if isinstance(v, int) else v[0]


def set_circular_padding_ext(model):
    """Pools first (CircularPool keeps ceil_mode), then shiftinv.set_circular_padding for the convolutions."""
    counts = {"pools_replaced": 0, "ceil_mode_pools": 0}
    for _, m in list(model.named_modules()):
        for cname, child in list(m.named_children()):
            if isinstance(child, (nn.MaxPool2d, nn.AvgPool2d)):
                kind = "max" if isinstance(child, nn.MaxPool2d) else "avg"
                k, s, p = _int(child.kernel_size), _int(child.stride), _int(child.padding)
                if kind == "max":
                    assert _int(child.dilation) == 1
                if kind == "avg" and p > 0:
                    counts["avgpool_with_padding"] = counts.get("avgpool_with_padding", 0) + 1
                counts["ceil_mode_pools"] += int(bool(child.ceil_mode))
                setattr(m, cname, CircularPool(kind, k, s, p, bool(child.ceil_mode)))
                counts["pools_replaced"] += 1
    counts["convs_and_other"] = set_circular_padding(model)
    return counts


def self_test():
    torch.manual_seed(0)
    for n in (112, 56, 14, 7, 111):
        x = torch.randn(1, 2, n, n, dtype=torch.float64)
        for k, s, p, ceil in ((3, 2, 0, True), (3, 1, 1, True), (2, 2, 0, True), (3, 2, 1, False), (3, 2, 0, False)):
            ref = nn.MaxPool2d(k, s, p, ceil_mode=ceil)(x)
            out = CircularPool("max", k, s, p, ceil)(x)
            assert out.shape == ref.shape, (n, k, s, p, ceil, out.shape, ref.shape)
            # identical away from the right/bottom border
            assert torch.equal(out[..., 1:-1, 1:-1], ref[..., 1:-1, 1:-1])


def _replace_last_linear(m, attr):
    head = getattr(m, attr)
    if isinstance(head, nn.Linear):
        setattr(m, attr, nn.Identity())
    else:  # Sequential ending in Linear
        assert isinstance(head[-1], nn.Linear), attr
        head[-1] = nn.Identity()


# arch, variant, nominal total stride, attribute holding the last Linear, map module, padding conversion
CONFIGS = [
    ("resnet18", "circular", 32, "fc", "layer4", "ext"),
    ("resnet50", "circular", 32, "fc", "layer4", "ext"),
    ("densenet121", "circular", 32, "classifier", "features", "ext"),
    ("mobilenet_v2", "circular", 32, "classifier", "features", "ext"),
    ("efficientnet_b0", "circular", 32, "classifier", "features", "ext"),
    ("convnext_tiny", "circular", 32, "classifier", "features", "ext"),
    ("regnet_y_400mf", "circular", 32, "fc", "trunk_output", "ext"),
    ("shufflenet_v2_x1_0", "circular", 32, "fc", "conv5", "ext"),
    ("mnasnet0_5", "circular", 32, "classifier", "layers", "ext"),
    ("vgg11_bn", "circular, flatten 7x7 (as released)", 32, "classifier", "features", "ext"),
    ("vgg11_bn", "circular, global average pooling", 32, "classifier", "features", "ext"),
    ("googlenet", "circular, CircularPool (ceil_mode kept)", 32, "fc", "inception5b", "ext"),
    ("googlenet", "circular, shiftinv.set_circular_padding only", 32, "fc", "inception5b", "shiftinv"),
    ("squeezenet1_1", "circular, global average pooling", 16, None, "features", "ext"),
    ("alexnet", "circular, flatten 6x6 (as released)", 32, "classifier", "features", "ext"),
    ("alexnet", "circular, global average pooling", 32, "classifier", "features", "ext"),
]


def predicted(arch, variant):
    if "flatten" in variant or arch in ("squeezenet1_1", "alexnet") or "shiftinv" in variant:
        return []
    return [32, 64]


def build(arch, variant, seed, head_attr, conversion):
    torch.manual_seed(seed)
    kw = {"aux_logits": False, "init_weights": True} if arch == "googlenet" else {}
    m = getattr(tvm, arch)(weights=None, **kw)
    if arch == "squeezenet1_1":
        m.classifier = nn.AdaptiveAvgPool2d(1)  # features -> global mean (the released head is conv, ReLU, mean)
    elif arch in ("vgg11_bn", "alexnet"):
        m.classifier = nn.Identity()  # the whole MLP classifier: its input is the flattened pooled map
    else:
        _replace_last_linear(m, head_attr)
    if "global average pooling" in variant and arch in ("vgg11_bn", "alexnet"):
        m.avgpool = nn.AdaptiveAvgPool2d(1)
    counts = set_circular_padding_ext(m) if conversion == "ext" else {"convs_and_other": set_circular_padding(m)}
    return m.double().eval(), counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-images", type=int, default=8)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    self_test()
    data = np.load(args.images)
    idx = np.linspace(0, len(data["images"]) - 1, args.n_images).round().astype(int)
    x = normalise_imagenet(torch.from_numpy(data["images"][idx]), dtype=torch.float64)[:, :, 16:240, 16:240]
    pair = torch.roll(torch.arange(len(x)), 1)

    runs, t0 = [], time.time()
    for arch, variant, stride, head_attr, map_attr, conversion in CONFIGS:
        if args.only and arch not in args.only:
            continue
        t = time.time()
        r, info = [], {}
        for seed in range(args.seeds):
            model, counts = build(arch, variant, seed, head_attr, conversion)
            shape = {}
            def record(mod, inp, out):  # must return None, or the hook would replace the module's output
                shape.setdefault("s", tuple(out.shape))
            hook = getattr(model, map_attr).register_forward_hook(record)
            with torch.no_grad():
                z0 = model(x)
                hook.remove()
                r.append([relative_change(z0, model(torch.roll(x, d, dims=-1)), pair) for d in SHIFTS])
            info = {"conversion_counts": counts, "final_map_shape": list(shape["s"][1:]), "feature_dim": z0.shape[1]}
        r = np.array(r)
        found = [d for j, d in enumerate(SHIFTS) if r[:, j].max() < EXACT]
        pred = predicted(arch, variant)
        side = info["final_map_shape"][-1]
        lattice = [d for d in SHIFTS if d % stride == 0]
        runs.append({"arch": arch, "variant": variant, "nominal_total_stride": stride, **info,
                     "map_side_times_stride_is_224": side * stride == 224,
                     "r": r.tolist(), "r_mean": r.mean(0).tolist(), "r_max": r.max(0).tolist(), "exact_shifts": found,
                     "predicted_exact_shifts": pred, "prediction_held": found == pred,
                     "matches_law_exact_at_multiples_of_32_only": found == lattice, "seconds": time.time() - t})
        print(f"{arch:18s} {variant:44s} S={stride:2d} map={info['final_map_shape']} exact={found} "
              f"predicted={pred} held={found == pred}  r(1)={r[:, 0].mean():.1e} r(16)={r[:, 4].mean():.1e} "
              f"r(32)max={r[:, 6].max():.1e}  [{time.time() - t:.0f} s]", flush=True)

    meta = {"shifts": SHIFTS, "n_images": args.n_images, "seeds": args.seeds, "dtype": "float64",
            "image_index": idx.tolist(), "crop": "[16:240, 16:240]", "threads": args.threads, "exact_threshold": EXACT,
            "torch": torch.__version__, "seconds": time.time() - t0}
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "runs": runs}, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
