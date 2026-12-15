"""Exploratory figures, drawn from results/*.json and results/e3.npz. Static, sized for LNCS (12.2 cm).

Run:  python make_figures.py --results ../results --out ../figures
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import bootstrap_ci  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
# categorical slots in fixed order (validated for colour-vision deficiency); markers repeat the identity for print
OPS = {"stride": ("#257de0", "o", "Strided convolution"), "max": ("#f47230", "s", "Max pooling"),
       "maxblur": ("#00b894", "^", "Max, then blur"), "avg": ("#f2a600", "D", "Average pooling"),
       "blur": ("#ee7fac", "v", "Blur pooling")}
MODELS = {"resnet50_v1": ("#257de0", "o", "ResNet-50, original recipe"), "resnet50_v2": ("#f47230", "s", "ResNet-50, new recipe"),
          "resnet50_aa": ("#00b894", "^", "ResNet-50, anti-aliased"), "vit_b_16": ("#f2a600", "D", "ViT-B/16")}
FLOOR = 1e-17  # exact zeros are drawn here on logarithmic axes

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.7,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def e1_run(e1, block, kind, pad="circular", stages=3, head="gap", width=16):
    for r in e1["runs"]:
        if (r["block"], r["kind"], r["pad"], r["stages"], r["head"], r["width"]) == (block, kind, pad, stages, head, width):
            return r
    raise KeyError(kind)


def fig_e1(e1, out):
    shifts = np.array(e1["meta"]["shifts"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.45, 1.15, 1.0], "wspace": 0.5})

    # (a) r(d) on a logarithmic axis: exact zeros at multiples of the stride
    ax = axes[0]
    for d, txt in ((8, "S = 8"), (16, "2S")):
        ax.axvline(d, color=INK2, lw=0.9, ls=(0, (5, 3)), zorder=1)
        ax.text(d - 2.0, 1e-4, txt.replace(" ", ""), color=INK2, ha="center", va="center", fontsize=6)
    none = np.array(e1_run(e1, "main", "none")["r"])
    handles = ax.plot(shifts[1:], np.maximum(none.mean(0)[1:], FLOOR), color=INK2, marker="x", markeredgecolor=INK2, lw=1.0,
                      ms=3.5, label="No sub-sampling", zorder=2)
    for kind, (col, mk, lab) in OPS.items():
        r = np.array(e1_run(e1, "main", kind)["r"])
        handles += ax.plot(shifts[1:], np.maximum(r.mean(0)[1:], FLOOR), color=col, marker=mk, label=lab, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3, 3)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
    ax.set_xticks(range(0, 17, 2))
    ax.set_xlabel("Shift d (pixels)")
    ax.set_ylabel("Output change r(d)")
    ax.set_title("a  Exact on a lattice")
    ax.axhspan(FLOOR / 3, 1e-12, color="#f3f3f3", zorder=0)
    ax.text(6.0, 3e-14, "exactly zero\n(rounding error)", color=INK2, fontsize=6, va="center", ha="center")

    # (b) between lattice shifts: operators at identical weights, one dot per initialisation
    ax = axes[1]
    off = [d for d in range(1, 8) if d % 4 != 0]
    rng = np.random.default_rng(0)
    for i, (kind, (col, mk, lab)) in enumerate(OPS.items()):
        rho = np.array(e1_run(e1, "main", kind)["r"])[:, off].mean(1)
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(rho)), rho, s=9, color=col, marker=mk, edgecolor="white", linewidth=0.4, zorder=3)
        ax.plot([i - 0.32, i + 0.32], [rho.mean()] * 2, color=INK, lw=1.2, zorder=4)
        ax.text(i, rho.max() * 1.3, f"{rho.mean():.3f}", ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlim(-0.6, len(OPS) - 0.4)
    ax.set_xticks(range(len(OPS)))
    ax.set_xticklabels(["Stride", "Max", "Max+\nblur", "Avg.", "Blur"], fontsize=6.3)
    ax.set_ylabel("Mean r between lattice shifts")
    ax.set_title("b  Same weights")
    ax.grid(axis="x", visible=False)

    # (c) mechanism: energy above the new Nyquist frequency
    ax = axes[2]
    for kind, (col, mk, lab) in OPS.items():
        run = e1_run(e1, "main", kind)
        rho = np.array(run["r"])[:, off].mean(1)
        al = np.array(run["aliasing_fraction_per_stage"]).mean(1)
        ax.scatter(al, rho, s=9, color=col, marker=mk, edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlim(0, None)
    ax.set_xlabel("Share of energy above the\nnew Nyquist frequency")
    ax.set_ylabel("Mean r between lattice shifts")
    ax.set_title("c  Aliased energy")
    fig.subplots_adjust(bottom=0.3)
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), handlelength=1.5, columnspacing=1.1,
               handletextpad=0.4)
    save(fig, out, "fig1_untrained_operators")


def fig_e2(e2, out):
    shifts = e2["meta"]["shifts"]
    style = {"resnet50/circular": ("#257de0", "o", "-", "ResNet-50, circular padding"),
             "resnet50/native": ("#257de0", "o", (0, (4, 2)), "ResNet-50, zero padding (as built)"),
             "vit_b_16/no_position": ("#f47230", "s", "-", "ViT-B/16, position embedding zeroed"),
             "vit_b_16/native": ("#f47230", "s", (0, (4, 2)), "ViT-B/16, as built")}
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    x = np.arange(len(shifts))
    for run in e2["runs"]:
        col, mk, ls, lab = style[f"{run['arch']}/{run['variant']}"]
        r = np.maximum(np.array(run["r"]).mean(0), FLOOR)
        ax.plot(x, r, color=col, marker=mk, ls=ls, label=lab, markerfacecolor=col if ls == "-" else "white",
                markeredgecolor="white" if ls == "-" else col)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3, 30)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
    ax.axhspan(FLOOR / 3, 1e-12, color="#f3f3f3", zorder=0)
    ax.text(0.0, 3e-14, "exactly zero (rounding error)", color=INK2, fontsize=6, va="center", ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels(shifts)
    ax.set_xlabel("Shift d (pixels), not to scale")
    ax.set_ylabel("Output change r(d)")
    ax.set_title("Untrained ResNet-50 and ViT-B/16 at 224 pixels")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.4)
    save(fig, out, "fig2_untrained_standard")


def consistency_with_ci(agree):
    c = agree.mean(1)
    ci = np.array([bootstrap_ci(a.astype(float), n_boot=1000) for a in agree])
    return c, ci[:, 0], ci[:, 1]


def fig_e3(e3, arr, out):
    dk, dc = np.array(e3["shifts_crop"]), np.array(e3["shifts_circular"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.3})

    ax = axes[0]
    for m, (col, mk, lab) in MODELS.items():
        key = f"{m}/native/crop/agree"
        if key not in arr:
            continue
        c, lo, hi = consistency_with_ci(arr[key])
        ax.fill_between(dk, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(dk, c, color=col, marker=mk, label=lab)
    ax.set_xlabel("Crop shift d (pixels)")
    ax.set_ylabel("Consistency c(d)")
    ax.set_xticks([1, 4, 8, 12, 16, 24, 32])
    ax.set_title("a  Released checkpoints, crop shifts")
    ax.legend(loc="upper right", handlelength=1.6, labelspacing=0.25)

    ax = axes[1]
    for d, txt in ((32, "S = 32"), (64, "2S")):
        ax.axvline(d, color=INK2, lw=0.9, ls=(0, (5, 3)), zorder=1)
        ax.annotate(txt, (d, 0.74), xycoords=("data", "axes fraction"), xytext=(-3, 0), textcoords="offset points",
                    color=INK2, ha="right", va="center", fontsize=6.5)
    m = "resnet50_v1"
    col = MODELS[m][0]
    c, lo, hi = consistency_with_ci(arr[f"{m}/native/circular/agree"])
    ax.fill_between(dc, lo, hi, color=INK2, alpha=0.12, lw=0)
    ax.plot(dc, c, color=INK2, marker="x", markeredgecolor=INK2, ms=3.5, label="Zero padding (as released)")
    c, lo, hi = consistency_with_ci(arr[f"{m}/circular/circular/agree"])
    ax.fill_between(dc, lo, hi, color=col, alpha=0.12, lw=0)
    ax.plot(dc, c, color=col, marker="o", label="Circular padding")
    ax.set_xlabel("Circular shift d (pixels)")
    ax.set_ylabel("Consistency c(d)")
    ax.set_xticks([1, 8, 16, 24, 32, 48, 64])
    ax.set_title("b  ResNet-50, original recipe, circular shifts")
    ax.legend(loc="lower left", handlelength=1.6, labelspacing=0.25)
    lo_all = min(a.get_ylim()[0] for a in axes) - 0.025
    for a in axes:
        a.set_ylim(lo_all, 1.012)
    save(fig, out, "fig3_pretrained")


def fig_e6(e6, arr, out, norm=None):
    P = e6["n_positions"]
    shifts = np.arange(1, P)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.65, 1.0], "wspace": 0.32})

    # (a) consistency against shift, averaged over every pair of window positions
    ax = axes[0]
    for d in (8, 16, 24, 32):
        ax.axvline(d, color=GRID, lw=2.2, zorder=0)
    summary = {}
    for m, (col, mk, lab) in MODELS.items():
        if f"{m}/pred" not in arr:
            continue
        pred = arr[f"{m}/pred"]
        per_image = np.stack([np.mean([pred[:, a] == pred[:, a + d] for a in range(P - d)], axis=0) for d in shifts])
        ci = np.array([bootstrap_ci(a, n_boot=1000) for a in per_image])
        ax.fill_between(shifts, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.plot(shifts, per_image.mean(1), color=col, marker=mk, ms=3.2, label=lab)
        key = f"{m}/native/centre"
        between = (norm[key] if norm is not None and key in norm else arr[f"{m}/between"]).mean()
        dist = arr[f"{m}/dist"]
        summary[m] = (np.mean([dist[:, a, a + 1] for a in range(P - 1)]) / between, arr[f"{m}/margin"].mean() / between)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.set_xlabel("Shift d between two windows (pixels)")
    ax.set_ylabel("Consistency c(d)")
    ax.set_title("a  All pairs of window positions")
    ax.legend(loc="upper right", handlelength=1.6, labelspacing=0.25, ncol=2, columnspacing=1.0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.035)

    # (b) two routes: output change under a one-pixel shift against the top-1 margin
    ax = axes[1]
    base = summary.get("resnet50_v1")
    for m, (col, mk, lab) in MODELS.items():
        if m not in summary:
            continue
        x, y = summary[m]
        if base is not None and m in ("resnet50_v2", "resnet50_aa"):
            ax.annotate("", xy=(x, y), xytext=base, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9, shrinkA=4, shrinkB=4))
        ax.scatter([x], [y], s=34, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=3)
        name = {"resnet50_v1": "Original recipe", "resnet50_v2": "New recipe", "resnet50_aa": "Anti-aliased", "vit_b_16": "ViT-B/16"}[m]
        dx, dy, ha, va = {"resnet50_v1": (0.003, -0.006, "left", "top"), "resnet50_v2": (-0.004, -0.002, "right", "top"),
                          "resnet50_aa": (0.0, 0.008, "center", "bottom"), "vit_b_16": (-0.004, 0.004, "right", "bottom")}[m]
        ax.text(x + dx, y + dy, name, fontsize=6.5, ha=ha, va=va)
    ax.set_xlim(0.04, 0.12)
    ax.set_ylim(0, 0.14)
    ax.set_xlabel("Logit change r at a 1-pixel shift")
    ax.set_ylabel("Top-1 margin / between-image distance")
    ax.set_title("b  Two routes")
    save(fig, out, "fig4_all_positions")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (res / "e1.json").exists():
        fig_e1(json.load(open(res / "e1.json")), out)
    if (res / "e2.json").exists():
        fig_e2(json.load(open(res / "e2.json")), out)
    if (res / "e3.json").exists():
        fig_e3(json.load(open(res / "e3.json")), np.load(res / "e3.npz"), out)
    if (res / "e6.json").exists():
        fig_e6(json.load(open(res / "e6.json")), np.load(res / "e6.npz"), out,
               np.load(res / "between_a.npz") if (res / "between_a.npz").exists() else None)


if __name__ == "__main__":
    main()
