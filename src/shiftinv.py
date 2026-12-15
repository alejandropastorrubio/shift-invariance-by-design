"""Shared code for the shift-invariance study. Nothing in this project trains a model.

Notation used throughout:
  T_d      horizontal shift of the input by d pixels
  z(x)     network output for image x (logits, or the pooled features where stated)
  r(d)     mean_i ||z(T_d x_i) - z(x_i)||  /  mean_i ||z(x_i) - z(x_j(i))||,  j(i) != i
           r = 0: invariant. r = 1: a shift changes the output as much as swapping the image.
  c(d)     consistency: share of images whose top-1 class is the same for x and T_d x
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS = ["none", "stride", "max", "avg", "blur", "maxblur"]


# --------------------------------------------------------------------------- small CNN (E1)
def _pad(x, pad, pad_mode):
    return F.pad(x, pad, mode="circular" if pad_mode == "circular" else "constant")


def dense_max(x, pad_mode):
    """max(x[i], x[i+1]) along both axes at stride 1. Sub-sampling it by 2 equals MaxPool2d(2)."""
    return F.max_pool2d(_pad(x, (0, 1, 0, 1), pad_mode), 2, stride=1)


def dense_box(x, pad_mode):
    """mean(x[i], x[i+1]) along both axes at stride 1. Sub-sampling it by 2 equals AvgPool2d(2)."""
    return F.avg_pool2d(_pad(x, (0, 1, 0, 1), pad_mode), 2, stride=1)


def binomial(x, pad_mode):
    """[1, 2, 1] x [1, 2, 1] / 16 low-pass filter at stride 1 (the blur of Zhang 2019)."""
    k = torch.tensor([1.0, 2.0, 1.0], dtype=x.dtype, device=x.device)
    k = (k[:, None] * k[None, :] / 16.0)[None, None].repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(_pad(x, (1, 1, 1, 1), pad_mode), k, groups=x.shape[1])


class Stage(nn.Module):
    """One stage: 3x3 convolution, ReLU and one down-sampling operator.

    Every operator is written as (something computed at stride 1) followed by keeping every second
    sample, so the signal that is about to be sub-sampled can be inspected.
      stride   convolution, sub-sample, ReLU   (identical to a stride-2 convolution followed by ReLU)
      max      convolution, ReLU, 2x2 max,   sub-sample   (identical to MaxPool2d(2))
      avg      convolution, ReLU, 2x2 mean,  sub-sample   (identical to AvgPool2d(2), as in LeNet)
      blur     convolution, ReLU, binomial filter, sub-sample
      maxblur  convolution, ReLU, 2x2 max, binomial filter, sub-sample (MaxBlurPool of Zhang 2019)
      none     convolution, ReLU, no sub-sampling
    """

    def __init__(self, c_in, c_out, kind, pad_mode):
        super().__init__()
        assert kind in KINDS and pad_mode in ("circular", "zeros")
        self.conv = nn.Conv2d(c_in, c_out, 3, stride=1, padding=1, padding_mode=pad_mode)
        self.kind, self.pad_mode = kind, pad_mode

    def before_subsampling(self, x):
        u = self.conv(x)
        if self.kind == "stride":
            return u
        u = F.relu(u)
        if self.kind == "max":
            return dense_max(u, self.pad_mode)
        if self.kind == "avg":
            return dense_box(u, self.pad_mode)
        if self.kind == "blur":
            return binomial(u, self.pad_mode)
        if self.kind == "maxblur":
            return binomial(dense_max(u, self.pad_mode), self.pad_mode)
        return u  # none

    def forward(self, x):
        u = self.before_subsampling(x)
        if self.kind == "none":
            return u
        y = u[..., ::2, ::2]
        return F.relu(y) if self.kind == "stride" else y


class SmallCNN(nn.Module):
    def __init__(self, kind, pad_mode="circular", width=16, stages=3, head="gap", n_out=10, in_size=32, seed=0):
        super().__init__()
        chans = [3] + [width * 2**s for s in range(stages)]
        self.stages = nn.ModuleList(Stage(chans[s], chans[s + 1], kind, pad_mode) for s in range(stages))
        self.head_kind = head
        side = in_size if kind == "none" else in_size // 2**stages
        self.fc = nn.Linear(chans[-1] * (1 if head == "gap" else side * side), n_out)
        # He initialisation from an explicit generator: for a given seed the convolution weights are the
        # same for every down-sampling operator, so operators are compared at identical weights.
        g = torch.Generator().manual_seed(seed)
        for st in self.stages:
            nn.init.kaiming_normal_(st.conv.weight, nonlinearity="relu", generator=g)
            nn.init.zeros_(st.conv.bias)
        nn.init.kaiming_normal_(self.fc.weight, nonlinearity="relu", generator=g)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x, return_presub=False):
        presub = []
        for st in self.stages:
            if return_presub and st.kind != "none":
                presub.append(st.before_subsampling(x))
            x = st(x)
        x = x.mean(dim=(2, 3)) if self.head_kind == "gap" else x.flatten(1)
        z = self.fc(x)
        return (z, presub) if return_presub else z


def aliasing_fraction(u):
    """Share of the non-constant energy of u (N, C, H, W) that lies at or above the Nyquist frequency of
    the grid obtained by keeping every second sample. That energy is what sub-sampling folds back."""
    n, c, h, w = u.shape
    p = torch.fft.fft2(u).abs() ** 2
    p = p.sum(dim=(0, 1))
    ky = torch.arange(h)[:, None].expand(h, w)
    kx = torch.arange(w)[None, :].expand(h, w)
    high = ((ky >= h // 4) & (ky <= h - h // 4)) | ((kx >= w // 4) & (kx <= w - w // 4))
    total = p.sum() - p[0, 0]
    return (p[high].sum() / total).item()


# --------------------------------------------------------------------------- metrics
def relative_change(z0, zd, pair):
    """r(d): see the module docstring. z0, zd: (N, K) outputs; pair: index of a different image."""
    return ((zd - z0).norm(dim=1).mean() / (z0 - z0[pair]).norm(dim=1).mean()).item()


def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05, stat=np.mean):
    """Percentile bootstrap interval of a statistic over images."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def bootstrap_ratio_ci(num, den, n_boot=2000, seed=0, alpha=0.05):
    """Interval for mean(num) / mean(den), resampling images (the same images in both)."""
    rng = np.random.default_rng(seed)
    num, den = np.asarray(num), np.asarray(den)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    stats = num[idx].mean(1) / den[idx].mean(1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


# --------------------------------------------------------------------------- padding intervention
class CircularMaxPool(nn.Module):
    """MaxPool2d whose border is filled by wrapping the feature map around instead of ignoring it."""

    def __init__(self, kernel_size, stride, padding):
        super().__init__()
        self.k, self.s, self.p = kernel_size, stride, padding

    def forward(self, x):
        k, s, p = self.k, self.s, self.p
        if p > 0:
            x = F.pad(x, (p, p, p, p), mode="circular")
        elif s == 1 and k > 1:  # size-preserving dense max used by anti-aliased networks
            x = F.pad(x, (0, k - 1, 0, k - 1), mode="circular")
        return F.max_pool2d(x, k, stride=s)


def set_circular_padding(model):
    """Replace every zero or reflection padding of a CNN by circular padding, leaving weights untouched.

    With circular padding a circular shift of the input by a multiple of the total stride permutes the
    final feature map exactly, so what remains of the shift sensitivity is due to sub-sampling alone.
    Returns the number of modules changed.
    """
    changed = 0
    for name, m in list(model.named_modules()):
        if isinstance(m, nn.Conv2d) and any(p > 0 for p in m.padding) and m.padding_mode != "circular":
            m.padding_mode = "circular"
            changed += 1
        if m.__class__.__name__ == "BlurPool" and hasattr(m, "pad_sizes"):
            m.pad = nn.CircularPad2d(tuple(m.pad_sizes))
            changed += 1
    for name, m in list(model.named_modules()):
        for child_name, child in list(m.named_children()):
            if isinstance(child, nn.MaxPool2d):
                k = child.kernel_size if isinstance(child.kernel_size, int) else child.kernel_size[0]
                s = child.stride if isinstance(child.stride, int) else child.stride[0]
                p = child.padding if isinstance(child.padding, int) else child.padding[0]
                setattr(m, child_name, CircularMaxPool(k, s, p))
                changed += 1
    return changed


# --------------------------------------------------------------------------- data
def load_cifar_test(path, n):
    d = np.load(path)
    x = torch.tensor(d["x_test"][:n], dtype=torch.float64) / 255.0
    return (x - x.mean(dim=(0, 2, 3), keepdim=True)) / x.std(dim=(0, 2, 3), keepdim=True)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalise_imagenet(x_uint8, dtype=torch.float32, device="cpu"):
    """uint8 (N, 3, H, W) -> standardised float tensor."""
    x = x_uint8.to(device=device, dtype=dtype) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=dtype, device=device)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=dtype, device=device)[None, :, None, None]
    return (x - mean) / std
