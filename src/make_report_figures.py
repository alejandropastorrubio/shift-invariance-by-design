"""Figures for the LNCS report, at print size (text width 12.2 cm). Reads results/, writes report/figures/.

Run:  python make_report_figures.py --results ../results --out ../report/figures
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

W = 4.8  # inches = 12.2 cm, the LNCS text width
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
OPS = {"stride": ("#257de0", "o", "Strided conv."), "max": ("#f47230", "s", "Max pooling"),
       "maxblur": ("#00b894", "^", "Max, then blur"), "avg": ("#f2a600", "D", "Average pooling"),
       "blur": ("#ee7fac", "v", "Blur pooling")}
MODELS = {"resnet50_v1": ("#257de0", "o", "ResNet-50, original recipe"), "resnet50_v2": ("#f47230", "s", "ResNet-50, new recipe"),
          "resnet50_aa": ("#00b894", "^", "ResNet-50, anti-aliased"), "vit_b_16": ("#f2a600", "D", "ViT-B/16")}
FLOOR = 1e-17

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "ytick.minor.size": 0, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.1, "lines.markersize": 3.2,
    "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 4,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def e1_run(e1, kind, block="main", pad="circular", stages=3, head="gap", width=16):
    for r in e1["runs"]:
        if (r["block"], r["kind"], r["pad"], r["stages"], r["head"], r["width"]) == (block, kind, pad, stages, head, width):
            return r
    raise KeyError(kind)


def zero_band(ax):
    ax.axhspan(FLOOR / 3, 1e-12, color="#f3f3f3", zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3, 5)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])


def fig1(e1, out):
    """Untrained small CNNs: the lattice (a) and the operators at identical weights (b)."""
    shifts = np.array(e1["meta"]["shifts"])
    fig = plt.figure(figsize=(W, 1.62))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[3.0, 1.0], wspace=0.36, hspace=0.12)
    top, low = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    axes = [top, fig.add_subplot(gs[:, 1])]
    none = np.array(e1_run(e1, "none")["r"])
    handles = []
    for ax in (top, low):  # the same curves on both parts of the broken axis
        for d in (8, 16):
            ax.axvline(d, color=INK2, lw=0.7, ls=(0, (5, 3)), zorder=1)
        h = ax.plot(shifts[1:], np.maximum(none.mean(0)[1:], FLOOR), color=INK2, marker="x", markeredgecolor=INK2, lw=0.8,
                    ms=2.6, label="No sub-sampling", zorder=2)
        for kind, (col, mk, lab) in OPS.items():
            r = np.array(e1_run(e1, kind)["r"])
            h += ax.plot(shifts[1:], np.maximum(r.mean(0)[1:], FLOOR), color=col, marker=mk, ms=2.7, lw=0.9, label=lab, zorder=3)
        handles = handles or h
        ax.set_yscale("log")
        ax.set_xlim(0.3, 16.7)
        ax.set_xticks(range(2, 17, 2))
    top.set_ylim(3e-3, 1.0)
    top.set_yticks([1e-2, 1e-1, 1])
    top.spines["bottom"].set_visible(False)
    top.tick_params(bottom=False, labelbottom=False)
    low.set_ylim(2e-17, 1e-14)
    low.set_yticks([1e-16])
    low.set_facecolor("#f3f3f3")
    low.grid(axis="y", visible=False)
    mark = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=5, linestyle="none", color="#8a8a8a", mec="#8a8a8a", mew=0.6, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **mark)
    low.plot([0], [1], transform=low.transAxes, **mark)
    low.set_xlabel("Shift $d$ (pixels)")
    top.set_ylabel("Output change $r(d)$")
    top.yaxis.set_label_coords(-0.2, 0.3)
    top.set_title("a")

    ax = axes[1]
    off = [d for d in range(1, 8) if d % 4 != 0]
    rng = np.random.default_rng(0)
    for i, (kind, (col, mk, lab)) in enumerate(OPS.items()):
        rho = np.array(e1_run(e1, kind)["r"])[:, off].mean(1)
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(rho)), rho, s=5, color=col, marker=mk, edgecolor="white", linewidth=0.3, zorder=3)
        ax.plot([i - 0.32, i + 0.32], [rho.mean()] * 2, color=INK, lw=0.9, zorder=4)
        ax.text(i, rho.max() * 1.3, f"{rho.mean():.3f}", ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlim(-0.6, len(OPS) - 0.4)
    ax.set_xticks(range(len(OPS)))
    ax.set_xticklabels(["Stride", "Max", "Max+\nblur", "Avg.", "Blur"], fontsize=6)
    ax.set_ylabel("Mean $r$ between lattice shifts")
    ax.set_title("b")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(bottom=0.33)
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=0.7,
               handletextpad=0.3, borderpad=0, fontsize=5.9)
    save(fig, out, "fig1_untrained")


def consistency_ci(agree):
    ci = np.array([bootstrap_ci(a.astype(float), n_boot=1000) for a in agree])
    return agree.mean(1), ci[:, 0], ci[:, 1]


def fig2(e2, e3, arr3, out):
    """The lattice in standard architectures: untrained (a) and pretrained with the padding swapped (b)."""
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.72), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.34})
    fig.subplots_adjust(bottom=0.38)
    ax = axes[0]
    shifts = e2["meta"]["shifts"]
    x = np.arange(len(shifts))
    style = {"resnet50/native": ("#257de0", "o", (0, (3, 2)), "ResNet-50, zero padding (as released)"),
             "resnet50/circular": ("#257de0", "o", "-", "ResNet-50, circular padding"),
             "vit_b_16/native": ("#f47230", "s", (0, (3, 2)), "ViT-B/16, as built"),
             "vit_b_16/no_position": ("#f47230", "s", "-", "ViT-B/16, no position embedding")}
    for key in style:
        run = next(r for r in e2["runs"] if f"{r['arch']}/{r['variant']}" == key)
        col, mk, ls, lab = style[f"{run['arch']}/{run['variant']}"]
        solid = ls == "-"
        ax.plot(x, np.maximum(np.array(run["r"]).mean(0), FLOOR), color=col, marker=mk, ls=ls, label=lab,
                markerfacecolor=col if solid else "white", markeredgecolor="white" if solid else col)
    zero_band(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(shifts, fontsize=5.6)
    ax.set_xlabel("Shift $d$ (pixels, not to scale)")
    ax.set_ylabel("Output change $r(d)$")
    ax.set_title("a")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=2.4, labelspacing=0.25,
               columnspacing=1.4, borderpad=0)

    ax = axes[1]
    dc = np.array(e3["shifts_circular"])
    for d in (32, 64):
        ax.axvline(d, color=INK2, lw=0.7, ls=(0, (5, 3)), zorder=1)
    c, lo, hi = consistency_ci(arr3["resnet50_v1/native/circular/agree"])
    ax.fill_between(dc, lo, hi, color="#257de0", alpha=0.10, lw=0)
    ax.plot(dc, c, color="#257de0", marker="o", ls=(0, (3, 2)), markerfacecolor="white", markeredgecolor="#257de0")
    c, lo, hi = consistency_ci(arr3["resnet50_v1/circular/circular/agree"])
    ax.fill_between(dc, lo, hi, color="#257de0", alpha=0.12, lw=0)
    ax.plot(dc, c, color="#257de0", marker="o")
    ax.set_ylim(0.78, 1.012)
    ax.set_xticks([1, 8, 16, 24, 32, 48, 64])
    ax.set_xlabel("Circular shift $d$ (pixels)")
    ax.set_ylabel("Consistency $c(d)$")
    ax.set_title("b")
    save(fig, out, "fig2_lattice")


PAIR_NAMES = {"resnet50": "ResNet-50", "resnet101": "ResNet-101", "resnext50_32x4d": "ResNeXt-50",
              "wide_resnet50_2": "Wide ResNet-50-2", "mobilenet_v2": "MobileNetV2"}


def fig3(e6, arr, out, norm=None, e11=None):
    """Pretrained checkpoints over all window pairs (a), the two routes to consistency (b) and, when the E11
    results exist, the recipe effect on consistency in five architectures (c)."""
    P = e6["n_positions"]
    shifts = np.arange(1, P)
    pairs = e11 is not None
    if pairs:  # spacer columns: panel b needs room for its axis label, panel c has no axis on the left
        fig = plt.figure(figsize=(W, 2.2))
        gs = fig.add_gridspec(1, 5, width_ratios=[1.5, 0.5, 1.0, 0.1, 0.92], wspace=0)
        axes = [fig.add_subplot(gs[0, i]) for i in (0, 2, 4)]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 1.88), gridspec_kw={"width_ratios": [1.7, 1.0], "wspace": 0.36})
    fig.subplots_adjust(bottom=0.34)

    def point(src, m, between):  # (r(1), margin / between-image distance, per-image mean consistency over shifts 1 to 8)
        pred, dist = src[f"{m}/pred"], src[f"{m}/dist"]
        small = np.mean([np.mean([pred[:, a] == pred[:, a + d] for a in range(P - d)], axis=0) for d in range(1, 9)], axis=0)
        return np.mean([dist[:, a, a + 1] for a in range(P - 1)]) / between.mean(), src[f"{m}/margin"].mean() / between.mean(), small

    ax = axes[0]
    for d in (8, 16, 24, 32):
        ax.axvline(d, color=GRID, lw=1.6, zorder=0)
    summary = {}
    for m, (col, mk, lab) in MODELS.items():
        pred = arr[f"{m}/pred"]
        per_image = np.stack([np.mean([pred[:, a] == pred[:, a + d] for a in range(P - d)], axis=0) for d in shifts])
        ci = np.array([bootstrap_ci(a, n_boot=1000) for a in per_image])
        ax.fill_between(shifts, ci[:, 0], ci[:, 1], color=col, alpha=0.12, lw=0)
        ax.plot(shifts, per_image.mean(1), color=col, marker=mk, ms=2.2, label=lab)
        key = f"{m}/native/centre"
        summary[m] = point(arr, m, norm[key] if norm is not None and key in norm else arr[f"{m}/between"])
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.set_yticks([0.85, 0.90, 0.95])
    ax.set_xlabel("Shift $d$ between two windows (pixels)")
    ax.set_ylabel("Consistency $c(d)$")
    ax.set_title("a")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), handlelength=1.4, labelspacing=0.2, ncol=2, columnspacing=0.8,
              borderpad=0)

    ax = axes[1]
    blue, orange = MODELS["resnet50_v1"][0], MODELS["resnet50_v2"][0]
    arrow = dict(arrowstyle="->", color=INK2, lw=0.7, shrinkA=3, shrinkB=3)
    if not pairs:
        base = summary["resnet50_v1"]
        names = {"resnet50_v1": "Original recipe", "resnet50_v2": "New recipe", "resnet50_aa": "Anti-aliased", "vit_b_16": "ViT-B/16"}
        place = {"resnet50_v1": (0.003, -0.006, "left", "top"), "resnet50_v2": (-0.004, 0.003, "right", "bottom"),
                 "resnet50_aa": (0.0, 0.009, "center", "bottom"), "vit_b_16": (0.0, 0.007, "center", "bottom")}
        for m, (col, mk, lab) in MODELS.items():
            xv, yv = summary[m][:2]
            if m in ("resnet50_v2", "resnet50_aa"):
                ax.annotate("", xy=(xv, yv), xytext=base[:2], arrowprops=arrow)
            ax.scatter([xv], [yv], s=18, color=col, marker=mk, edgecolor="white", linewidth=0.6, zorder=3)
            dx, dy, ha, va = place[m]
            ax.text(xv + dx, yv + dy, names[m], fontsize=5.4, ha=ha, va=va)
        ax.set_xlim(0.04, 0.12)
        ax.set_ylim(0, 0.145)
    else:
        e11_arr, label_at = e11
        rows = {}
        for i, (arch, name) in enumerate(PAIR_NAMES.items(), 1):
            old, new = arch + "_v1", arch + "_v2"
            if f"{old}/pred" in e11_arr:
                po, pn = point(e11_arr, old, e11_arr[f"{old}/between_all"]), point(e11_arr, new, e11_arr[f"{new}/between_all"])
            elif arch == "resnet50":
                po, pn = summary["resnet50_v1"], summary["resnet50_v2"]
            else:
                continue
            rows[i] = (name, pn[2] - po[2])
            ax.annotate("", xy=pn[:2], xytext=po[:2], arrowprops=arrow)
            ax.scatter([po[0]], [po[1]], s=14, color=blue, marker="o", edgecolor="white", linewidth=0.5, zorder=3)
            ax.scatter([pn[0]], [pn[1]], s=14, color=orange, marker="s", edgecolor="white", linewidth=0.5, zorder=3)
            dx, dy, ha, va = label_at.get(arch, (0.004, 0.0, "left", "center"))
            ax.text(pn[0] + dx, pn[1] + dy, str(i), fontsize=6.6, ha=ha, va=va, fontweight="bold")
        for m, text, (dx, dy, ha, va) in (("resnet50_aa", "Anti-\naliased", label_at.get("resnet50_aa", (0.0, 0.008, "center", "bottom"))),
                                          ("vit_b_16", "ViT", label_at.get("vit_b_16", (0.004, 0.0, "left", "center")))):
            col, mk, _ = MODELS[m]
            xv, yv = summary[m][:2]
            if m == "resnet50_aa":
                ax.annotate("", xy=(xv, yv), xytext=summary["resnet50_v1"][:2], arrowprops=arrow)
            ax.scatter([xv], [yv], s=16, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=3)
            ax.text(xv + dx, yv + dy, text, fontsize=6.2, ha=ha, va=va, linespacing=0.9)
        ax.set_xlim(0.045, 0.135)
        ax.set_ylim(0, 0.15)
        ax.set_xticks([0.06, 0.09, 0.12])
        ax.set_yticks([0, 0.05, 0.10, 0.15])
        ax.set_yticklabels(["0", "0.05", "0.10", "0.15"])
    ax.set_xlabel("Logit change $r(1)$")
    ax.set_ylabel("Top-1 margin (relative)")
    ax.set_title("b")

    if pairs:
        ax = axes[2]
        ax.axvline(0, color="#bdbdbd", lw=0.7, zorder=1)
        n_rows = len(PAIR_NAMES)
        for i, (name, diff) in rows.items():
            y = n_rows - i
            lo, hi = bootstrap_ci(100 * diff)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.0, solid_capstyle="round", zorder=2)
            ax.scatter([100 * diff.mean()], [y], s=13, color=INK, edgecolor="white", linewidth=0.5, zorder=3)
            ax.text(0.03, y + 0.2, f"{i}  {name}", transform=ax.get_yaxis_transform(), fontsize=6.2, ha="left", va="bottom")
        ax.set_ylim(-0.45, n_rows - 0.2)
        ax.set_xlim(-1.6, 5.2)
        ax.set_xticks([0, 2, 4])
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Change in mean $c$,\nshifts 1 to 8 (points)")
        ax.set_title("c")
    save(fig, out, "fig3_pretrained")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig1(json.load(open(res / "e1.json")), out)
    fig2(json.load(open(res / "e2.json")), json.load(open(res / "e3.json")), np.load(res / "e3.npz"), out)
    # label offsets in panel b (data units), set by eye for the measured values
    label_at = {"resnet50": (0.004, -0.003, "left", "top"), "resnet101": (-0.001, 0.007, "center", "bottom"),
                "resnext50_32x4d": (0.004, 0.0, "left", "center"), "wide_resnet50_2": (-0.004, 0.0, "right", "center"),
                "mobilenet_v2": (0.0, 0.008, "center", "bottom"), "resnet50_aa": (0.001, -0.008, "center", "top"),
                "vit_b_16": (0.004, 0.004, "left", "bottom")}
    fig3(json.load(open(res / "e6.json")), np.load(res / "e6.npz"), out,
         np.load(res / "between_a.npz") if (res / "between_a.npz").exists() else None,
         (np.load(res / "e11.npz"), label_at) if (res / "e11.npz").exists() else None)


if __name__ == "__main__":
    main()
