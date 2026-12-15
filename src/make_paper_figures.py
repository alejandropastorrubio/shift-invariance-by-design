"""Figures for the standalone paper (paper/). Reuses the three report figures and adds Fig. 4, the margin check.

Run:  python make_paper_figures.py --results ../results --out ../paper/figures
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_report_figures as rf  # noqa: E402  (sets the matplotlib style)

plt = rf.plt


def flips_and_ratio(arr, m, P=33):
    pred, margin, dist = arr[f"{m}/pred"], arr[f"{m}/margin"], arr[f"{m}/dist"]
    flip = np.stack([pred[:, i] != pred[:, i + 1] for i in range(P - 1)], 1).ravel()
    ratio = np.stack([margin[:, i] / np.maximum(dist[:, i, i + 1], 1e-12) for i in range(P - 1)], 1).ravel()
    return flip, ratio


def fig4(e6_arr, summary, out, bins=20):
    """(a) Flip rate between neighbouring windows against margin / logit change, ResNet-50 checkpoints.
    (b) Observed over predicted flip rate at a given margin, per architecture (new recipe against original)."""
    fig, axes = plt.subplots(1, 2, figsize=(rf.W, 1.95), gridspec_kw={"width_ratios": [1.0, 0.8], "wspace": 0.95})
    ax = axes[0]
    data = {m: flips_and_ratio(e6_arr, m) for m in ("resnet50_v1", "resnet50_v2", "resnet50_aa")}
    pooled = np.concatenate([r for _, r in data.values()])
    edges = np.quantile(pooled, np.linspace(0, 1, bins + 1))
    for m, (flip, ratio) in data.items():
        col, mk, lab = rf.MODELS[m]
        b = np.clip(np.digitize(ratio, edges[1:-1]), 0, bins - 1)
        x = np.array([np.median(ratio[b == k]) for k in range(bins)])
        y = np.array([flip[b == k].mean() for k in range(bins)])
        keep = y > 0
        ax.plot(x[keep], y[keep], color=col, marker=mk, ms=2.8, label=lab)
    ax.axvline(np.sqrt(2), color=rf.INK2, lw=0.7, ls=(0, (4, 3)))
    ax.text(np.sqrt(2) * 0.88, 0.0006, "bound", fontsize=6, color=rf.INK2, va="bottom", ha="right", rotation=90)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Margin / one-pixel logit change")
    ax.set_ylabel("Flip rate")
    ax.set_title("a")
    ax.set_xlim(0.008, 2.2)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    names = {"resnet50": "ResNet-50", "resnet101": "ResNet-101", "resnext50_32x4d": "ResNeXt-50",
             "wide_resnet50_2": "Wide ResNet-50-2", "mobilenet_v2": "MobileNetV2"}
    rows = [(names[a], summary["e11"]["pairs"][a]["flip_transfer"], rf.MODELS["resnet50_v2"][0]) for a in names]
    other = summary["e11"]["flip_transfer_vs_resnet50_original"]
    rows += [("Anti-aliased ResNet-50", other["resnet50_aa"], rf.MODELS["resnet50_aa"][0]),
             ("ViT-B/16", other["vit_b_16"], rf.MODELS["vit_b_16"][0])]
    ax.axvline(1, color="#bdbdbd", lw=0.7)
    for i, (name, ft, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot(ft["ci95"], [y, y], color=col, lw=1.1, solid_capstyle="round")
        ax.scatter([ft["actual_over_predicted"]], [y], s=14, color=col, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.2)
    ax.set_xlim(0.8, 2.5)
    ax.set_xticks([1, 1.5, 2, 2.5])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Observed / predicted flip rate")
    ax.set_title("b")
    fig.subplots_adjust(bottom=0.31)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.2, borderpad=0)
    rf.save(fig, out, "fig4_margin_check")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report_figs = Path(__file__).resolve().parent.parent / "report" / "figures"
    for name in ("fig1_untrained", "fig2_lattice", "fig3_pretrained"):
        shutil.copy(report_figs / f"{name}.pdf", out / f"{name}.pdf")
    fig4(np.load(res / "e6.npz"), json.load(open(res / "summary.json")), out)


if __name__ == "__main__":
    main()
