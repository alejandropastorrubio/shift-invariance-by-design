"""The figure at the top of the README, in a light and a dark version. Reads results/e3.json.

Run:  python src/make_readme_figure.py --results results --out docs/images
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": {"ink": "#191919", "ink2": "#666666", "grid": "#e4e4e4", "rest": "#9c9c9c", "hit": "#257de0"},
    "dark": {"ink": "#efefef", "ink2": "#9c9c9c", "grid": "#333333", "rest": "#7a7a7a", "hit": "#338ced"},
}
STRIDE = 32  # total stride of ResNet-50


def draw(shifts, kept, theme, path):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8.4, 3.5))
    hits = [d % STRIDE == 0 for d in shifts]
    for hit, colour, size in ((False, t["rest"], 46), (True, t["hit"], 110)):
        ax.scatter([d for d, h in zip(shifts, hits) if h == hit], [k for k, h in zip(kept, hits) if h == hit],
                   s=size, color=colour, zorder=3, linewidths=0)
    for d, k, h in zip(shifts, kept, hits):
        if h:
            ax.annotate(f"{d} pixels: {k:.0f}%", (d, k), xytext=(0, -12), textcoords="offset points",
                        ha="right" if d == max(shifts) else "center", va="top", color=t["ink"], fontsize=11,
                        fontweight="bold")
        elif d in (1, 31, 33):
            ax.annotate(f"{k:.1f}%", (d, k), xytext=(-8 if d == 31 else 8, 0), textcoords="offset points",
                        ha="right" if d == 31 else "left", va="center", color=t["ink2"], fontsize=10)
    ax.set_xlim(-1, 66)
    ax.set_ylim(84, 101.5)
    ax.set_xticks([1, 8, 16, 24, 32, 48, 64])
    ax.set_yticks([85, 90, 95, 100], ["85%", "90%", "95%", "100%"])
    ax.set_xlabel("How far the photo is shifted, in pixels", color=t["ink2"], fontsize=10)
    ax.set_title("Share of 1,000 photos that keep the same label", loc="left", color=t["ink"], fontsize=11, pad=12)
    ax.tick_params(colors=t["ink2"], labelsize=9.5, length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.08, metadata={"Date": None})
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("docs/images"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "readme"
    e3 = json.loads((a.results / "e3.json").read_text())
    run = next(r for r in e3["runs"] if (r["model"], r["padding"], r["condition"]) == ("resnet50_v1", "circular", "circular"))
    for theme in THEMES:
        draw(e3["shifts_circular"], [100 * c for c in run["consistency"]], theme, a.out / f"shift-{theme}.svg")
