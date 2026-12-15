"""Turn the raw results into the numbers and verdicts used in the paper.

Reads results/e1.json to e11.json and the matching .npz files; writes results/summary.json and results/summary.md.
Decision rules were fixed before the runs:
  H1  rejected if a shift by a multiple of the total stride changes the output, or if any other shift
      leaves it unchanged, for the unfiltered operators (strided convolution, max pooling)
  H2  rejected if average or blur pooling does not change the output less than max pooling and strided
      convolution at identical weights, beyond the spread over initialisations
  H3  rejected if the difference in consistency between two training recipes of one architecture is
      clearly smaller than the difference produced by changing the architecture
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shiftinv import bootstrap_ci, bootstrap_ratio_ci  # noqa: E402

EXACT = 1e-10   # below this a change is counted as exactly zero (float64 rounding is about 1e-15)
SMALL = [1, 2, 3, 4, 6, 8]  # "small shifts" used to summarise pretrained networks


def sci(x):
    return "n/a" if x is None else f"{x:.1e}"


def abs_difference_ci(a, b, n_boot=2000, seed=0):
    """Interval for |mean(a)| - |mean(b)|, resampling the same images in both."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    stat = np.abs(a[idx].mean(1)) - np.abs(b[idx].mean(1))
    return float(np.abs(a.mean()) - np.abs(b.mean())), float(np.quantile(stat, 0.025)), float(np.quantile(stat, 0.975))


def e1_analysis(e1, lines):
    shifts = e1["meta"]["shifts"]
    out = {"n_images": e1["meta"]["n_images"]}
    runs = e1["runs"]

    def get(block, kind, pad="circular", stages=3, head="gap", width=16):
        for r in runs:
            if (r["block"], r["kind"], r["pad"], r["stages"], r["head"], r["width"]) == (block, kind, pad, stages, head, width):
                return np.array(r["r"]), r
        raise KeyError((block, kind, pad, stages, head, width))

    # ---- H1: where is the output exactly invariant?
    lines += ["## E1: untrained CNNs", "",
              f"{e1['meta']['n_images']} CIFAR-10 test images, 20 random initialisations, float64. "
              "r(d) is the output change under a d-pixel circular shift divided by the output change between two different images.", "",
              "### H1: exact invariance and the stride lattice (circular padding, global average pooling)", "",
              "| Operator | Total stride S | Largest r at multiples of S | Shifts with r below 1e-10 | Smallest r at all other shifts |",
              "|---|---|---|---|---|"]
    h1_rows, h1_ok = [], True
    for stages in (1, 2, 3, 4):
        for kind in ("stride", "max", "avg", "blur", "maxblur", "none"):
            block = "main" if stages == 3 else "strides"
            try:
                r, meta = get(block, kind, stages=stages)
            except KeyError:
                continue
            S = meta["total_stride"]
            lattice = [d for d in shifts if d > 0 and d % S == 0]
            exact = [d for d in shifts if d > 0 and r[:, d].max() < EXACT]
            others = [d for d in shifts if d > 0 and d not in exact]
            row = {"kind": kind, "stages": stages, "S": S,
                   "max_r_on_lattice": float(r[:, lattice].max()) if lattice else None,
                   "exact_shifts": exact,
                   "min_r_elsewhere": float(r[:, others].min()) if others else None}
            h1_rows.append(row)
            if lattice and row["max_r_on_lattice"] >= EXACT:
                h1_ok = False
            if kind in ("stride", "max") and exact != lattice:
                h1_ok = False
            exact_txt = "every shift" if len(exact) == len(shifts) - 1 else (", ".join(map(str, exact)) or "none")
            lines.append(f"| {kind} | {S} | {sci(row['max_r_on_lattice'])} | {exact_txt} | {sci(row['min_r_elsewhere'])} |")
    out["h1_rows"], out["h1_supported"] = h1_rows, h1_ok
    lines += ["", f"H1 verdict: {'supported' if h1_ok else 'REJECTED'}. With strided convolution and max pooling the output is "
              "unchanged exactly at multiples of S and nowhere else. Average, blur and max-blur pooling are also exact at "
              "multiples of S/2: their last sub-sampling is cancelled by the global average.", ""]

    # controls
    r_flat_none, _ = get("flatten", "none", head="flatten")
    r_flat_stride, _ = get("flatten", "stride", head="flatten")
    r_zero_none, _ = get("main", "none", pad="zeros")
    r_zero_stride, _ = get("main", "stride", pad="zeros")
    out["controls"] = {
        "flatten_none_r_min": float(r_flat_none[:, 1:].min()), "flatten_stride_r8_mean": float(r_flat_stride[:, 8].mean()),
        "zeros_none_r1_mean": float(r_zero_none[:, 1].mean()), "zeros_none_r16_mean": float(r_zero_none[:, 16].mean()),
        "zeros_stride_r8_mean": float(r_zero_stride[:, 8].mean())}
    c = out["controls"]
    lines += ["Controls:", "",
              f"- Flatten instead of global average pooling: no shift leaves the output unchanged, even without any sub-sampling "
              f"(smallest r {c['flatten_none_r_min']:.2f}). Convolution gives equivariance; invariance needs the pooling.",
              f"- Zero padding without sub-sampling: r(1) = {c['zeros_none_r1_mean']:.3f}, r(16) = {c['zeros_none_r16_mean']:.3f}. "
              f"With strided convolution r(8) = {c['zeros_stride_r8_mean']:.3f} instead of 0: the border alone breaks the lattice result.", ""]

    # ---- H2: operators at identical weights
    off = [d for d in range(1, 8) if d % 4 != 0]  # shifts at which no operator is exactly invariant
    kinds = ["stride", "max", "maxblur", "avg", "blur"]
    rho = {k: get("main", k)[0][:, off].mean(1) for k in kinds}
    alias = {k: np.array(get("main", k)[1]["aliasing_fraction_per_stage"]).mean(1) for k in kinds}
    lines += ["### H2: which operator keeps the output stable between lattice shifts", "",
              f"Mean r over the shifts {off} (no operator is exact there), 20 initialisations, identical weights across operators.", "",
              "| Operator | r, mean (std over initialisations) | r(1) | Share of energy above the new Nyquist frequency |", "|---|---|---|---|"]
    h2 = {"off_lattice_shifts": off, "per_kind": {}}
    for k in kinds:
        r1 = get("main", k)[0][:, 1]
        h2["per_kind"][k] = {"rho_mean": float(rho[k].mean()), "rho_std": float(rho[k].std(ddof=1)),
                             "r1_mean": float(r1.mean()), "r1_std": float(r1.std(ddof=1)),
                             "aliasing_mean": float(alias[k].mean()), "aliasing_std": float(alias[k].std(ddof=1))}
        lines.append(f"| {k} | {rho[k].mean():.4f} ({rho[k].std(ddof=1):.4f}) | {r1.mean():.4f} | {alias[k].mean():.3f} ({alias[k].std(ddof=1):.3f}) |")
    pairs, h2_ok = [], True
    for filtered in ("avg", "blur", "maxblur"):
        for unfiltered in ("stride", "max"):
            ratio = rho[unfiltered] / rho[filtered]
            wins = int((rho[filtered] < rho[unfiltered]).sum())
            lo, hi = bootstrap_ci(ratio, stat=np.mean)
            pairs.append({"filtered": filtered, "unfiltered": unfiltered, "seeds_where_filtered_is_lower": wins,
                          "n_seeds": len(ratio), "mean_ratio": float(ratio.mean()), "ratio_ci95": [lo, hi]})
            h2_ok &= wins == len(ratio)
    h2["pairs"], h2["supported"] = pairs, bool(h2_ok)
    x = np.concatenate([alias[k] for k in kinds])
    y = np.concatenate([rho[k] for k in kinds])
    rs_all = stats.spearmanr(x, y)
    rs_means = stats.spearmanr([alias[k].mean() for k in kinds], [rho[k].mean() for k in kinds])
    h2["spearman_aliasing_vs_r"] = {"all_points": float(rs_all.statistic), "n_points": int(len(x)), "kind_means": float(rs_means.statistic)}
    lines += ["", "Paired comparison, same initialisation with two operators (ratio of r, unfiltered / filtered):", "",
              "| Filtered | Unfiltered | Initialisations where filtered is lower | Mean ratio (95% bootstrap interval over initialisations) |", "|---|---|---|---|"]
    for p in pairs:
        lines.append(f"| {p['filtered']} | {p['unfiltered']} | {p['seeds_where_filtered_is_lower']} of {p['n_seeds']} | "
                     f"{p['mean_ratio']:.1f} ({p['ratio_ci95'][0]:.1f} to {p['ratio_ci95'][1]:.1f}) |")
    order_r = sorted(kinds, key=lambda k: rho[k].mean())
    order_a = sorted(kinds, key=lambda k: alias[k].mean())
    h2["order_by_r"], h2["order_by_aliasing"] = order_r, order_a
    lines += ["", f"H2 verdict: {'supported' if h2_ok else 'REJECTED'}. "
              f"r is positively associated with the share of energy above the new Nyquist frequency "
              f"(Spearman {rs_all.statistic:.2f} over {len(x)} networks; {rs_means.statistic:.2f} over the five operator means), "
              f"but the ordering is not identical: by r it is {' < '.join(order_r)}, by energy share {' < '.join(order_a)}.", ""]
    # robustness: width 32 and zero padding
    w = {k: get("width", k, width=32)[0][:, off].mean(1) for k in ("stride", "max", "avg", "blur")}
    z = {k: get("main", k, pad="zeros")[0][:, 1] for k in kinds}
    h2["width32_rho_mean"] = {k: float(v.mean()) for k, v in w.items()}
    h2["zeros_r1_mean"] = {k: float(v.mean()) for k, v in z.items()}
    lines += ["Robustness: " + "; ".join(f"{k} {v.mean():.4f}" for k, v in w.items()) + " at twice the width (10 initialisations). "
              "With zero padding r(1) is " + ", ".join(f"{k} {v.mean():.3f}" for k, v in z.items()) + ".", ""]
    out["h2"] = h2
    return out


def e2_analysis(e2, lines):
    shifts = e2["meta"]["shifts"]
    lines += ["## E2: untrained ResNet-50 and ViT-B/16 at 224 pixels", "",
              f"{e2['meta']['n_images']} ImageNetV2 images, {e2['meta']['seeds']} random initialisations, float64, pooled features. Mean r over initialisations.", "",
              "| Network | " + " | ".join(f"d={d}" for d in shifts) + " |", "|---|" + "---|" * len(shifts)]
    out = {}
    for run in e2["runs"]:
        r = np.array(run["r"])
        key = f"{run['arch']}/{run['variant']}"
        exact = [d for j, d in enumerate(shifts) if r[:, j].max() < EXACT]
        out[key] = {"r_mean": dict(zip(map(str, shifts), r.mean(0).tolist())), "exact_shifts": exact,
                    "min_r_elsewhere": float(min(r[:, j].min() for j, d in enumerate(shifts) if d not in exact))}
        lines.append(f"| {key} | " + " | ".join(f"{v:.1e}" for v in r.mean(0)) + " |")
    lines += ["", "Shifts with r below 1e-10 in every initialisation: " +
              "; ".join(f"{k}: {v['exact_shifts'] or 'none'}" for k, v in out.items()) + ".", ""]
    return out


def e3_analysis(e3, arr, lines, norm_file=None):
    def norm(m, padding, cond):
        key = f"{m}/{padding}/{'centre' if cond == 'circular' else 'left'}"
        if norm_file is not None and key in norm_file:
            return norm_file[key]
        return arr[f"{m}/{padding}/{cond}/between"]  # distance to the neighbouring class only: biased low

    dc, dk = e3["shifts_circular"], e3["shifts_crop"]
    models = [m for m in ("resnet50_v1", "resnet50_v2", "resnet50_aa", "vit_b_16") if f"{m}/native/crop/agree" in arr]
    label = {"resnet50_v1": "ResNet-50, original recipe", "resnet50_v2": "ResNet-50, new recipe",
             "resnet50_aa": "ResNet-50, anti-aliased", "vit_b_16": "ViT-B/16"}
    out = {"models": {}, "n_images": e3["n_images"]}
    small_k = [dk.index(d) for d in SMALL]

    def per_image(model, padding, cond, idx):
        return arr[f"{model}/{padding}/{cond}/agree"][idx].mean(0)

    lines += ["## E3: public pretrained checkpoints, as released", "",
              f"{e3['n_images']} ImageNetV2 images (one per class). Consistency c(d) is the share of images whose top-1 class is unchanged by a d-pixel shift. "
              f"Small shifts are d = {SMALL}. Intervals are 95% bootstrap intervals over images.", "",
              "| Network | Top-1 accuracy | c(1), crop shift | Mean c over small crop shifts | Same, images classified correctly | r over small crop shifts |",
              "|---|---|---|---|---|---|"]
    for m in models:
        a = per_image(m, "native", "crop", small_k)
        c1 = arr[f"{m}/native/crop/agree"][0].astype(float)
        correct0 = arr[f"{m}/native/crop/correct"][0]
        change = arr[f"{m}/native/crop/change"][small_k].mean(0)
        between = norm(m, "native", "crop")
        acc = float(arr[f"{m}/native/circular/correct"][0].mean())
        res = {"accuracy_centre_crop": acc, "accuracy_ci95": list(bootstrap_ci(arr[f"{m}/native/circular/correct"][0].astype(float))),
               "c1_crop": float(c1.mean()), "c1_crop_ci95": list(bootstrap_ci(c1)),
               "c_small_crop": float(a.mean()), "c_small_crop_ci95": list(bootstrap_ci(a)),
               "c_small_crop_correct_only": float(a[correct0].mean()), "c_small_crop_correct_only_ci95": list(bootstrap_ci(a[correct0])),
               "r_small_crop": float(change.mean() / between.mean()), "r_small_crop_ci95": list(bootstrap_ratio_ci(change, between))}
        # circular shifts with the released padding: is there anything special about the stride lattice?
        ag = arr[f"{m}/native/circular/agree"]
        res["c_circular_native"] = {str(d): float(ag[j].mean()) for j, d in enumerate(dc)}
        out["models"][m] = res
        lines.append(f"| {label[m]} | {acc:.3f} | {res['c1_crop']:.3f} ({res['c1_crop_ci95'][0]:.3f} to {res['c1_crop_ci95'][1]:.3f}) | "
                     f"{res['c_small_crop']:.3f} ({res['c_small_crop_ci95'][0]:.3f} to {res['c_small_crop_ci95'][1]:.3f}) | "
                     f"{res['c_small_crop_correct_only']:.3f} ({res['c_small_crop_correct_only_ci95'][0]:.3f} to {res['c_small_crop_correct_only_ci95'][1]:.3f}) | "
                     f"{res['r_small_crop']:.3f} ({res['r_small_crop_ci95'][0]:.3f} to {res['r_small_crop_ci95'][1]:.3f}) |")

    sel = [1, 8, 15, 16, 17, 31, 32, 33, 64]
    lines += ["", "Circular shifts with the released padding: is the stride lattice (32 pixels; 16 for the ViT patches) visible?", "",
              "| Network | " + " | ".join(f"c({d})" for d in sel) + " |", "|---|" + "---|" * len(sel)]
    for m in models:
        cc = out["models"][m]["c_circular_native"]
        lines.append(f"| {label[m]} | " + " | ".join(f"{cc[str(d)]:.3f}" for d in sel) + " |")

    # ---- H3: paired differences in consistency over small crop shifts
    def diff(a_model, b_model, cond="crop"):
        idx = small_k if cond == "crop" else [dc.index(d) for d in SMALL]
        d = per_image(a_model, "native", cond, idx) - per_image(b_model, "native", cond, idx)
        lo, hi = bootstrap_ci(d)
        return {"difference": float(d.mean()), "ci95": [lo, hi]}, d

    h3 = {}
    lines += ["", "### H3: training recipe against architecture (paired over the same images, small crop shifts)", "",
              "| Comparison | What changes | Difference in consistency (95% interval) |", "|---|---|---|"]
    comparisons = [("recipe", "resnet50_v2", "resnet50_v1", "training recipe only"),
                   ("anti_aliasing", "resnet50_aa", "resnet50_v1", "down-sampling layers (fine-tuned from the original)"),
                   ("vit", "vit_b_16", "resnet50_v1", "architecture family and recipe")]
    d_store = {}
    for key, a, b, what in comparisons:
        if a in models and b in models:
            h3[key], d_store[key] = diff(a, b)
            lines.append(f"| {label[a]} minus {label[b]} | {what} | {h3[key]['difference']:+.3f} ({h3[key]['ci95'][0]:+.3f} to {h3[key]['ci95'][1]:+.3f}) |")
    if "recipe" in d_store and "anti_aliasing" in d_store:
        est, lo, hi = abs_difference_ci(d_store["recipe"], d_store["anti_aliasing"])
        h3["abs_recipe_minus_abs_anti_aliasing"] = {"difference": est, "ci95": [lo, hi]}
        rejected = hi < 0
        h3["supported"] = bool(not rejected)
        lines += ["", f"Size of the recipe effect minus size of the anti-aliasing effect: {est:+.3f} ({lo:+.3f} to {hi:+.3f}). "
                  f"H3 verdict: {'supported' if not rejected else 'REJECTED'} "
                  "(rejected only if the recipe effect is clearly the smaller of the two).", ""]
        if "vit" in d_store:
            est, lo, hi = abs_difference_ci(d_store["recipe"], d_store["vit"])
            h3["abs_recipe_minus_abs_vit"] = {"difference": est, "ci95": [lo, hi]}
            lines += [f"Size of the recipe effect minus size of the ResNet-to-ViT effect: {est:+.3f} ({lo:+.3f} to {hi:+.3f}); "
                      "that comparison changes architecture and recipe together.", ""]
    out["h3"] = h3

    # ---- is the recipe gain a by-product of accuracy? compare on images both networks classify correctly
    def matched(a_model, b_model):
        both = arr[f"{a_model}/native/crop/correct"][0] & arr[f"{b_model}/native/crop/correct"][0]
        d = (per_image(a_model, "native", "crop", small_k) - per_image(b_model, "native", "crop", small_k))[both]
        lo, hi = bootstrap_ci(d)
        return {"n_images": int(both.sum()), "difference": float(d.mean()), "ci95": [lo, hi]}

    out["matched_correct"] = {key: matched(a, b) for key, a, b, _ in comparisons if a in models and b in models}
    lines += ["Same comparisons restricted to images that both networks classify correctly without a shift:", "",
              "| Comparison | Images | Difference in consistency (95% interval) |", "|---|---|---|"]
    for key, a, b, _ in comparisons:
        if key in out["matched_correct"]:
            mm = out["matched_correct"][key]
            lines.append(f"| {label[a]} minus {label[b]} | {mm['n_images']} | {mm['difference']:+.3f} ({mm['ci95'][0]:+.3f} to {mm['ci95'][1]:+.3f}) |")
    lines.append("")

    # ---- is the stride or patch lattice visible in the released networks?
    def bump(model, cond, centre, neighbours):
        ds = dk if cond == "crop" else dc
        ag = arr[f"{model}/native/{cond}/agree"].astype(float)
        d = ag[ds.index(centre)] - np.mean([ag[ds.index(n)] for n in neighbours], axis=0)
        lo, hi = bootstrap_ci(d)
        return {"difference": float(d.mean()), "ci95": [lo, hi]}

    out["lattice_bumps"] = {}
    lines += ["Is the lattice visible in the released networks? Consistency at a lattice shift minus the mean of its neighbours:", "",
              "| Network | Crop shift: c(16) minus c(15), c(17) | Circular shift: c(16) minus c(15), c(17) | Circular shift: c(32) minus c(31), c(33) | Crop shift: c(8) minus c(16) |",
              "|---|---|---|---|---|"]
    for m in models:
        b = {"crop16": bump(m, "crop", 16, [15, 17]), "circ16": bump(m, "circular", 16, [15, 17]),
             "circ32": bump(m, "circular", 32, [31, 33]), "crop8_minus_16": bump(m, "crop", 8, [16])}
        out["lattice_bumps"][m] = b
        lines.append(f"| {label[m]} | " + " | ".join(
            f"{b[k]['difference']:+.3f} ({b[k]['ci95'][0]:+.3f} to {b[k]['ci95'][1]:+.3f})" for k in ("crop16", "circ16", "circ32", "crop8_minus_16")) + " |")
    lines.append("")

    # ---- E4: circular padding at inference
    lines += ["## E4: the same checkpoints with circular padding (circular shifts)", "",
              "| Network | Accuracy, released padding | Accuracy, circular padding | c(32) released | c(32) circular | r(32) circular, float32 | r(32) circular, float64 | Mean c at small shifts, released | Mean c at small shifts, circular |",
              "|---|---|---|---|---|---|---|---|---|"]
    e4 = {}
    exact64 = {r["model"]: r["r"] for r in e3["runs"] if r["condition"] == "circular_float64"}
    small_c = [dc.index(d) for d in SMALL]
    for m in models:
        if f"{m}/circular/circular/agree" not in arr:
            continue
        nat, cir = arr[f"{m}/native/circular/agree"], arr[f"{m}/circular/circular/agree"]
        j32 = dc.index(32)
        r32 = float(arr[f"{m}/circular/circular/change"][j32].mean() / norm(m, "circular", "circular").mean())
        a_nat, a_cir = nat[small_c].mean(0), cir[small_c].mean(0)
        d = a_cir - a_nat
        e4[m] = {"accuracy_native": float(arr[f"{m}/native/circular/correct"][0].mean()),
                 "accuracy_circular": float(arr[f"{m}/circular/circular/correct"][0].mean()),
                 "c32_native": float(nat[j32].mean()), "c32_circular": float(cir[j32].mean()),
                 "c64_native": float(nat[dc.index(64)].mean()), "c64_circular": float(cir[dc.index(64)].mean()),
                 "r32_circular_float32": r32, "r_circular_float64": exact64.get(m),
                 "c_small_native": float(a_nat.mean()), "c_small_circular": float(a_cir.mean()),
                 "c_small_circular_minus_native": float(d.mean()), "c_small_difference_ci95": list(bootstrap_ci(d)),
                 "c_circular_padding": {str(dd): float(cir[j].mean()) for j, dd in enumerate(dc)},
                 "highest_c_off_lattice_circular": float(max(cir[j].mean() for j, dd in enumerate(dc) if dd % 32))}
        x = e4[m]
        r64 = x["r_circular_float64"]["32"] if x["r_circular_float64"] else float("nan")
        lines.append(f"| {label[m]} | {x['accuracy_native']:.3f} | {x['accuracy_circular']:.3f} | {x['c32_native']:.3f} | {x['c32_circular']:.3f} | "
                     f"{r32:.1e} | {r64:.1e} | {x['c_small_native']:.3f} | {x['c_small_circular']:.3f} |")
    out["e4"] = e4
    lines += ["", "With circular padding: " + "; ".join(
        f"{label[m]}: c(64) = {x['c64_circular']:.3f}, highest c at a shift that is not a multiple of 32 = {x['highest_c_off_lattice_circular']:.3f}, "
        f"change in mean c at shifts 1 to 8 = {x['c_small_circular_minus_native']:+.3f} ({x['c_small_difference_ci95'][0]:+.3f} to {x['c_small_difference_ci95'][1]:+.3f})"
        for m, x in e4.items()) + "."]
    lines.append("")
    return out


def e5_analysis(e5, lines):
    lines += ["## E5: the pooling-cancellation law (H4)", "",
              f"Untrained three-stage CNN (total stride 8), circular padding, global average pooling, {e5['meta']['n_images']} images, "
              f"{e5['meta']['seeds']} initialisations, float64. Only the filter of the last stage changes. "
              "Law: a shift of S/2 changes the output by H(pi) a + H(pi)^2 b; a and b are solved from the two reference filters.", "",
              "| Last-stage filter | H(pi) | r at a shift of S/2 (mean) | Largest r at a shift of S | Largest error of the law's prediction |", "|---|---|---|---|---|"]
    ok = True
    for row in e5["rows"]:
        zero = abs(row["H_pi"]) < 1e-12
        ok &= (row["r_half_max"] < EXACT) if zero else (row["r_half_min"] > 1e-6)
        ok &= row["prediction_error_max"] < 1e-9 and row["r_full_max"] < EXACT
        lines.append(f"| {row['filter']} | {row['H_pi']:+.4f} | {row['r_half_mean']:.1e} | {row['r_full_max']:.1e} | "
                     f"{row['prediction_error_max']:.1e} ({row['role']}) |")
    lines += ["", f"H4 verdict: {'supported' if ok else 'REJECTED'}. The output is unchanged by a shift of S/2 exactly when H(pi) = 0, "
              "and the two-parameter law predicts the change for every other filter to rounding error.", ""]
    return {"rows": e5["rows"], "h4_supported": bool(ok)}


def e10_analysis(e10, lines):
    shifts = e10["meta"]["shifts"]
    r = {k: np.array(v) for k, v in e10["r"].items()}
    lines += ["## E10: the operators with a flattening classifier, as in LeNet", "",
              f"Untrained three-stage CNN (S = 8, circular padding), flatten then a linear layer, {e10['meta']['n_images']} images, {e10['meta']['seeds']} initialisations.", "",
              "| Operator | r(1) | r(4) | r(8) | Smallest r at any shift, any initialisation |", "|---|---|---|---|---|"]
    out = {}
    for k, a in r.items():
        out[k] = {"r1": float(a[:, 0].mean()), "r4": float(a[:, 3].mean()), "r8": float(a[:, 7].mean()), "min": float(a.min())}
        lines.append(f"| {k} | {out[k]['r1']:.3f} | {out[k]['r4']:.3f} | {out[k]['r8']:.3f} | {out[k]['min']:.3f} |")
    ratio = r["max"][:, 0] / r["avg"][:, 0]
    lo, hi = bootstrap_ci(ratio)
    out["max_over_avg_r1"] = {"value": float(ratio.mean()), "ci95": [lo, hi], "avg_lower_in": int((ratio > 1).sum()), "n": len(ratio)}
    lines += ["", f"No shift is exact with any operator. At a one-pixel shift, max pooling changes the output {ratio.mean():.1f} times more than "
              f"average pooling ({lo:.1f} to {hi:.1f}; average lower in {(ratio > 1).sum()} of {len(ratio)} initialisations).", ""]
    return out


def auc(score, positive):
    """Probability that a random positive has a higher score than a random negative."""
    ranks = stats.rankdata(score)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def flip_transfer(old, new, bins=20, n_boot=1000, seed=0):
    """Is margin / one-pixel logit change a common scale across checkpoints?

    Post hoc check, added on 14 Dec 2026 after an independent review; it has no rejection rule. Returns the
    flip rate between neighbouring windows that `new` would have if, at each value of margin / logit change
    (quantile bins of the pooled values), it flipped as often as `old`, next to the rate it has. The interval
    of actual / predicted is a bootstrap over images with the bin edges held fixed.
    """
    edges = np.quantile(np.concatenate([old["ratio"].ravel(), new["ratio"].ravel()]), np.linspace(0, 1, bins + 1))[1:-1]
    b_old, b_new = np.digitize(old["ratio"], edges), np.digitize(new["ratio"], edges)

    def both(i):
        tot = np.bincount(b_old[i].ravel(), minlength=bins)
        hit = np.bincount(b_old[i].ravel(), weights=old["flip"][i].ravel().astype(float), minlength=bins)
        w = np.bincount(b_new[i].ravel(), minlength=bins).astype(float)
        ok = tot > 0
        return float((hit[ok] / tot[ok] * w[ok]).sum() / w[ok].sum()), float(new["flip"][i].mean())

    n = old["flip"].shape[0]
    predicted, actual = both(np.arange(n))
    rng = np.random.default_rng(seed)
    stat = [a / p for p, a in (both(rng.integers(0, n, n)) for _ in range(n_boot))]
    return {"predicted": predicted, "actual": actual, "actual_over_predicted": actual / predicted,
            "ci95": [float(np.quantile(stat, 0.025)), float(np.quantile(stat, 0.975))], "bins": bins}


def e6_analysis(e6, arr, lines, norm_file=None):
    P = e6["n_positions"]
    models = [r["model"] for r in e6["runs"]]
    label = {"resnet50_v1": "ResNet-50, original recipe", "resnet50_v2": "ResNet-50, new recipe",
             "resnet50_aa": "ResNet-50, anti-aliased", "vit_b_16": "ViT-B/16"}

    def agree(m, d):  # per-image share of window pairs d pixels apart that get the same top-1 class
        pred = arr[f"{m}/pred"]
        return np.mean([pred[:, a] == pred[:, a + d] for a in range(P - d)], axis=0)

    def pair_dist(m, d):
        dist = arr[f"{m}/dist"]
        return np.mean([dist[:, a, a + d] for a in range(P - d)], axis=0)

    def est(x):
        lo, hi = bootstrap_ci(x)
        return {"value": float(np.mean(x)), "ci95": [lo, hi]}

    def show(e, digits=3):
        return f"{e['value']:+.{digits}f} ({e['ci95'][0]:+.{digits}f} to {e['ci95'][1]:+.{digits}f})"

    out = {"models": {}}
    small = list(range(1, 9))
    lines += ["## E6: every pair of window positions (robustness check of E3, and H5 to H7)", "",
              f"{e6['n_images']} ImageNetV2 images, {P} window positions per image; consistency at d pixels is averaged over the {P} - d pairs of windows d pixels apart.", "",
              "| Network | c(1) | Mean c, shifts 1 to 8 | c(8) | c(16) | c(24) | r(1) | Top-1 margin / between-image distance | Margin / logit change at 1 pixel |", "|---|---|---|---|---|---|---|---|---|"]
    per = {}
    for m in models:
        a = {d: agree(m, d) for d in range(1, P)}
        key = f"{m}/native/centre"
        between = norm_file[key] if norm_file is not None and key in norm_file else arr[f"{m}/between"]
        per[m] = {"a": a, "small": np.mean([a[d] for d in small], axis=0), "margin": arr[f"{m}/margin"].mean(1), "between": between,
                  "correct": arr[f"{m}/correct"][:, 16]}
        r1 = pair_dist(m, 1)
        res = {"c": {str(d): float(a[d].mean()) for d in range(1, P)}, "c1": est(a[1]), "c_small": est(per[m]["small"]),
               "r1": float(r1.mean() / between.mean()), "r1_ci95": list(bootstrap_ratio_ci(r1, between)),
               "margin_normalised": float(per[m]["margin"].mean() / between.mean()),
               "margin_normalised_ci95": list(bootstrap_ratio_ci(per[m]["margin"], between)),
               # needs no between-image normaliser: how many one-pixel logit changes fit into the margin
               "margin_over_change": float(per[m]["margin"].mean() / r1.mean()),
               "margin_over_change_ci95": list(bootstrap_ratio_ci(per[m]["margin"], r1))}
        # mechanism: a flip between neighbouring windows requires the margin to be at most sqrt(2) times the logit change
        pred, margin, dist = arr[f"{m}/pred"], arr[f"{m}/margin"], arr[f"{m}/dist"]
        flip = np.stack([pred[:, a_] != pred[:, a_ + 1] for a_ in range(P - 1)], 1)
        ratio = np.stack([margin[:, a_] / np.maximum(dist[:, a_, a_ + 1], 1e-12) for a_ in range(P - 1)], 1)
        res["flip_rate_adjacent"] = float(flip.mean())
        res["flips_violating_bound"] = int((ratio[flip] > np.sqrt(2) * (1 + 1e-4)).sum())
        res["auc_margin_over_change_predicts_flip"] = auc(-ratio.ravel(), flip.ravel())
        out["models"][m] = res
        lines.append(f"| {label[m]} | {res['c1']['value']:.3f} | {res['c_small']['value']:.3f} ({res['c_small']['ci95'][0]:.3f} to {res['c_small']['ci95'][1]:.3f}) | "
                     f"{a[8].mean():.3f} | {a[16].mean():.3f} | {a[24].mean():.3f} | {res['r1']:.3f} ({res['r1_ci95'][0]:.3f} to {res['r1_ci95'][1]:.3f}) | "
                     f"{res['margin_normalised']:.3f} ({res['margin_normalised_ci95'][0]:.3f} to {res['margin_normalised_ci95'][1]:.3f}) | "
                     f"{res['margin_over_change']:.2f} ({res['margin_over_change_ci95'][0]:.2f} to {res['margin_over_change_ci95'][1]:.2f}) |")

    # ---- H3 again, with all window pairs
    h3 = {}
    lines += ["", "H3 re-tested on all window pairs (difference in mean consistency over shifts 1 to 8, paired over images):", ""]
    for key, a_m, b_m in (("recipe", "resnet50_v2", "resnet50_v1"), ("anti_aliasing", "resnet50_aa", "resnet50_v1"), ("vit", "vit_b_16", "resnet50_v1")):
        if a_m in per and b_m in per:
            h3[key] = est(per[a_m]["small"] - per[b_m]["small"])
            lines.append(f"- {label[a_m]} minus {label[b_m]}: {show(h3[key])}")
    if "recipe" in h3 and "anti_aliasing" in h3:
        e, lo, hi = abs_difference_ci(per["resnet50_v2"]["small"] - per["resnet50_v1"]["small"], per["resnet50_aa"]["small"] - per["resnet50_v1"]["small"])
        h3["abs_recipe_minus_abs_anti_aliasing"] = {"value": e, "ci95": [lo, hi]}
        h3["supported"] = bool(hi >= 0)
        lines += [f"- Size of the recipe effect minus size of the anti-aliasing effect: {e:+.3f} ({lo:+.3f} to {hi:+.3f}). "
                  f"H3: {'not rejected' if hi >= 0 else 'REJECTED'}.", ""]
    lines.append("Restricted to images that both networks classify correctly at the centre window: " + "; ".join(
        f"{key} {show(est((per[a_m]['small'] - per[b_m]['small'])[per[a_m]['correct'] & per[b_m]['correct']]))}"
        for key, a_m, b_m in (("recipe", "resnet50_v2", "resnet50_v1"), ("anti-aliasing", "resnet50_aa", "resnet50_v1"))
        if a_m in per and b_m in per) + ".")
    lines.append("")
    for key, a_m, b_m in (("recipe", "resnet50_v2", "resnet50_v1"), ("anti_aliasing", "resnet50_aa", "resnet50_v1")):
        if a_m in per and b_m in per:
            h3[key + "_both_correct"] = est((per[a_m]["small"] - per[b_m]["small"])[per[a_m]["correct"] & per[b_m]["correct"]])
    out["h3"] = h3

    # ---- H5: lattice signature in CNNs, and whether the new recipe flattens it (rules fixed before the run)
    def bump(m, centre, neighbours):
        return per[m]["a"][centre] - np.mean([per[m]["a"][n] for n in neighbours], axis=0)

    h5 = {}
    lines += ["### H5: the stride lattice is visible in released CNNs, and the new recipe flattens it", "",
              "| Network | c(16) minus mean of c(15), c(17) | c(8) minus mean of c(7), c(9) | c(4) minus mean of c(3), c(5) |", "|---|---|---|---|"]
    for m in models:
        h5[m] = {"bump16": est(bump(m, 16, [15, 17])), "bump8": est(bump(m, 8, [7, 9])), "bump4": est(bump(m, 4, [3, 5]))}
        lines.append(f"| {label[m]} | {show(h5[m]['bump16'])} | {show(h5[m]['bump8'])} | {show(h5[m]['bump4'])} |")
    if "resnet50_v1" in per:
        h5["supported_signature"] = bool(h5["resnet50_v1"]["bump16"]["ci95"][0] > 0)
        if "resnet50_v2" in per:
            h5["v1_minus_v2_bump16"] = est(bump("resnet50_v1", 16, [15, 17]) - bump("resnet50_v2", 16, [15, 17]))
            h5["supported_flattening"] = bool(h5["v1_minus_v2_bump16"]["ci95"][0] > 0)
            lines += ["", f"Bump at 16 pixels, original recipe minus new recipe: {show(h5['v1_minus_v2_bump16'])}. "
                      f"H5a (signature present in the original ResNet-50): {'supported' if h5['supported_signature'] else 'REJECTED'}. "
                      f"H5b (new recipe flattens it): {'supported' if h5['supported_flattening'] else 'REJECTED'}.", ""]
    # profile of the bump c(d) - mean(c(d-1), c(d+1)) over all d: which shifts stand out?
    profile = {m: {d: float(bump(m, d, [d - 1, d + 1]).mean()) for d in range(2, P - 1)} for m in models}
    h5["bump_profile"] = {m: {str(d): v for d, v in pr.items()} for m, pr in profile.items()}
    for m in models:
        pr = profile[m]
        on4 = [v for d, v in pr.items() if d % 4 == 0]
        off4 = [v for d, v in pr.items() if d % 4 != 0]
        on16 = [v for d, v in pr.items() if d % 16 == 0]
        off16 = [v for d, v in pr.items() if d % 16 != 0]
        h5[m]["bump_positive_at_multiples_of_4"] = f"{sum(v > 0 for v in on4)} of {len(on4)}"
        h5[m]["bump_positive_elsewhere"] = f"{sum(v > 0 for v in off4)} of {len(off4)}"
        lines.append(f"- {label[m]}: bump positive at {sum(v > 0 for v in on4)} of {len(on4)} multiples of 4 and at "
                     f"{sum(v > 0 for v in off4)} of {len(off4)} other shifts; at multiples of 16: {sum(v > 0 for v in on16)} of {len(on16)}, "
                     f"elsewhere {sum(v > 0 for v in off16)} of {len(off16)}. Lowest c(d) at d = {min(per[m]['a'], key=lambda d: per[m]['a'][d].mean())}.")
    lines.append("")
    out["h5"] = h5

    # ---- H6: ViT consistency depends on the shift relative to the patch
    if "vit_b_16" in per:
        a = per["vit_b_16"]["a"]
        h6 = {"c8_minus_c16": est(a[8] - a[16]), "c24_minus_c16": est(a[24] - a[16]),
              "half_patch_minus_whole_patch": est((a[8] + a[24]) / 2 - (a[16] + a[32]) / 2)}
        h6["supported"] = bool(h6["c8_minus_c16"]["ci95"][1] < 0)
        out["h6"] = h6
        lines += ["### H6: ViT-B/16 is least consistent at half-patch shifts", "",
                  f"c(8) minus c(16): {show(h6['c8_minus_c16'])}. c(24) minus c(16): {show(h6['c24_minus_c16'])}. "
                  f"Half-patch shifts (8, 24) minus whole-patch shifts (16, 32): {show(h6['half_patch_minus_whole_patch'])}. "
                  f"H6: {'supported' if h6['supported'] else 'REJECTED'}.", ""]

    # ---- H7: two routes to consistency
    if all(m in per for m in ("resnet50_v1", "resnet50_v2", "resnet50_aa")):
        def ratio_diff(key, a_m, b_m, n_boot=2000):
            rng = np.random.default_rng(0)
            idx = rng.integers(0, e6["n_images"], size=(n_boot, e6["n_images"]))
            f = lambda m, i: per[m][key][i].mean(-1) / per[m]["between"][i].mean(-1)  # noqa: E731
            all_idx = np.arange(e6["n_images"])
            stat = f(a_m, idx) - f(b_m, idx)
            return {"value": float(f(a_m, all_idx) - f(b_m, all_idx)), "ci95": [float(np.quantile(stat, 0.025)), float(np.quantile(stat, 0.975))]}

        for m in models:
            per[m]["d1"] = pair_dist(m, 1)
        h7 = {"margin_v2_minus_v1": ratio_diff("margin", "resnet50_v2", "resnet50_v1"),
              "margin_aa_minus_v1": ratio_diff("margin", "resnet50_aa", "resnet50_v1"),
              "r1_v2_minus_v1": ratio_diff("d1", "resnet50_v2", "resnet50_v1"),
              "r1_aa_minus_v1": ratio_diff("d1", "resnet50_aa", "resnet50_v1")}
        h7["supported"] = bool(h7["r1_aa_minus_v1"]["ci95"][1] < 0 and h7["r1_v2_minus_v1"]["ci95"][0] >= 0 - 1e-12
                               and h7["margin_v2_minus_v1"]["ci95"][0] > 0)
        out["h7"] = h7
        lines += ["### H7: anti-aliasing lowers the output change, the new recipe raises the margin", "",
                  "| Compared with the original ResNet-50 | Change in r(1) | Change in margin / between-image distance |", "|---|---|---|",
                  f"| ResNet-50, new recipe | {show(h7['r1_v2_minus_v1'])} | {show(h7['margin_v2_minus_v1'])} |",
                  f"| ResNet-50, anti-aliased | {show(h7['r1_aa_minus_v1'])} | {show(h7['margin_aa_minus_v1'])} |", "",
                  f"H7: {'supported' if h7['supported'] else 'REJECTED'} (supported only if anti-aliasing lowers r(1), the new recipe does not, and the new recipe raises the margin).", "",
                  "Mechanism check on neighbouring windows: a flip requires the top-1 margin to be at most sqrt(2) times the logit change. "
                  + "; ".join(f"{label[m]}: flip rate {out['models'][m]['flip_rate_adjacent']:.3f}, flips violating the bound {out['models'][m]['flips_violating_bound']}, "
                              f"AUC of margin/change for predicting a flip {out['models'][m]['auc_margin_over_change_predicts_flip']:.3f}" for m in models) + ".", ""]
    return out



def e11_analysis(e11, arr, e6_arr, norm_a, lines):
    """Recipe pairs. New recipe minus original recipe, per architecture; the rules P1 to P4 are in e11_recipe_pairs.py.

    ResNet-50 is taken from E6 (same images, protocol and statistics), which also checks this function
    against e6_analysis: its ResNet-50 row must equal the E6 numbers.
    """
    import models
    P, n = e11["n_positions"], e11["n_images"]
    runs = {r["model"]: r for r in e11["runs"]}

    def load(m):
        src = arr if f"{m}/pred" in arr else e6_arr
        pred, margin, dist = src[f"{m}/pred"], src[f"{m}/margin"], src[f"{m}/dist"]
        between = arr[f"{m}/between_all"] if f"{m}/between_all" in arr else norm_a[f"{m}/native/centre"]
        a = {d: np.mean([pred[:, i] == pred[:, i + d] for i in range(P - d)], axis=0) for d in range(1, P)}
        flip = np.stack([pred[:, i] != pred[:, i + 1] for i in range(P - 1)], 1)
        ratio = np.stack([margin[:, i] / np.maximum(dist[:, i, i + 1], 1e-12) for i in range(P - 1)], 1)
        return {"a": a, "small": np.mean([a[d] for d in range(1, 9)], axis=0), "bump16": a[16] - (a[15] + a[17]) / 2,
                "margin": margin.mean(1), "d1": np.mean([dist[:, i, i + 1] for i in range(P - 1)], axis=0),
                "between": between, "correct": src[f"{m}/correct"][:, 16],
                "violations": int((ratio[flip] > np.sqrt(2) * (1 + 1e-4)).sum()), "flip_rate": float(flip.mean()),
                "auc": auc(-ratio.ravel(), flip.ravel()), "flip": flip, "ratio": ratio,
                "auc_margin_alone": auc(-margin[:, :P - 1].ravel(), flip.ravel())}

    def est(x):
        lo, hi = bootstrap_ci(x)
        return {"value": float(np.mean(x)), "ci95": [lo, hi]}

    def ratio_diff(key, new, old, n_boot=2000, alpha=0.05):  # as in e6_analysis: difference of two ratios of means
        idx = np.random.default_rng(0).integers(0, n, size=(n_boot, n))
        f = lambda m, i: m[key][i].mean(-1) / m["between"][i].mean(-1)  # noqa: E731
        stat = f(new, idx) - f(old, idx)
        return {"value": float(f(new, np.arange(n)) - f(old, np.arange(n))),
                "ci95": [float(np.quantile(stat, alpha / 2)), float(np.quantile(stat, 1 - alpha / 2))]}

    def pts(e):
        return f"{100 * e['value']:+.1f} ({100 * e['ci95'][0]:+.1f} to {100 * e['ci95'][1]:+.1f})"

    def show(e):
        return f"{e['value']:+.3f} ({e['ci95'][0]:+.3f} to {e['ci95'][1]:+.3f})"

    out = {"pairs": {}}
    lines += ["## E11: the recipe comparison on five architectures (replication of H3 and H7 across checkpoints)", "",
              f"{n} ImageNetV2 images, {P} window positions, the E6 protocol. Each row is the new-recipe checkpoint minus the "
              "original-recipe checkpoint of one architecture, paired over images, with 95% bootstrap intervals over images. "
              "ResNet-50 is the E6 pair; the other four were first loaded for E11, after the rules P1 to P4 were written.", "",
              "| Architecture | Accuracy, original / new | Mean c, shifts 1 to 8, original / new | P1: change in mean c (points) | Same, images both classify correctly | "
              "r(1), original / new | P2: change in r(1) | Margin / between-image distance, original / new | P3: change in margin | "
              "Margin / logit change at 1 pixel, original / new | P1 to P3 |", "|" + "---|" * 11]
    descr, calib, raw_lines, strata_lines, loaded = [], [], [], [], {}
    for arch, (old_name, new_name) in models.PAIRS.items():
        if not all(f"{m}/pred" in arr or (e6_arr is not None and f"{m}/pred" in e6_arr) for m in (old_name, new_name)):
            continue
        old, new = load(old_name), load(new_name)
        loaded[old_name], loaded[new_name] = old, new
        both = old["correct"] & new["correct"]
        res = {"accuracy": [float(old["correct"].mean()), float(new["correct"].mean())],
               "c_small": [float(old["small"].mean()), float(new["small"].mean())],
               "p1_c_small_change": est(new["small"] - old["small"]),
               "c_small_change_both_correct": est((new["small"] - old["small"])[both]), "n_both_correct": int(both.sum()),
               "r1": [float(old["d1"].mean() / old["between"].mean()), float(new["d1"].mean() / new["between"].mean())],
               "p2_r1_change": ratio_diff("d1", new, old),
               "margin": [float(old["margin"].mean() / old["between"].mean()), float(new["margin"].mean() / new["between"].mean())],
               "p3_margin_change": ratio_diff("margin", new, old),
               "margin_over_change": [float(old["margin"].mean() / old["d1"].mean()), float(new["margin"].mean() / new["d1"].mean())],
               "bump16_original": est(old["bump16"]), "bump16_new": est(new["bump16"]),
               "bump16_original_minus_new": est(old["bump16"] - new["bump16"]),
               "flip_rate": [old["flip_rate"], new["flip_rate"]], "auc_margin_predicts_flip": [old["auc"], new["auc"]],
               "auc_margin_alone": [old["auc_margin_alone"], new["auc_margin_alone"]],
               "flip_transfer": flip_transfer(old, new), "flip_transfer_10_bins": flip_transfer(old, new, bins=10, n_boot=1)["actual_over_predicted"],
               "p4_flips_violating_bound": old["violations"] + new["violations"],
               "device_vs_cpu_float64": [runs[m]["device_vs_cpu_float64"] for m in (old_name, new_name) if m in runs],
               "new_checkpoint_for_e11": old_name in runs}
        res["p1"] = bool(res["p1_c_small_change"]["ci95"][0] > 0)
        res["p2"] = bool(res["p2_r1_change"]["ci95"][0] >= 0)
        res["p3"] = bool(res["p3_margin_change"]["ci95"][0] > 0)
        if old_name in runs:  # the 12 tests of E11 (P1 to P3 on four new pairs) with Bonferroni intervals
            a12 = 0.05 / 12
            lows = [bootstrap_ci(new["small"] - old["small"], n_boot=20000, alpha=a12)[0],
                    ratio_diff("d1", new, old, n_boot=20000, alpha=a12)["ci95"][0],
                    ratio_diff("margin", new, old, n_boot=20000, alpha=a12)["ci95"][0]]
            res["bonferroni_12_lower_bounds"] = [float(v) for v in lows]
            res["bonferroni_12_verdicts"] = [bool(lows[0] > 0), bool(lows[1] >= 0), bool(lows[2] > 0)]
        out["pairs"][arch] = res
        verdict = " ".join(f"P{i} {'yes' if res[f'p{i}'] else 'NO'}" for i in (1, 2, 3))
        lines.append(f"| {models.PAIR_LABELS[arch]} | {res['accuracy'][0]:.3f} / {res['accuracy'][1]:.3f} | {res['c_small'][0]:.3f} / {res['c_small'][1]:.3f} | "
                     f"{pts(res['p1_c_small_change'])} | {pts(res['c_small_change_both_correct'])} | {res['r1'][0]:.3f} / {res['r1'][1]:.3f} | "
                     f"{show(res['p2_r1_change'])} | {res['margin'][0]:.3f} / {res['margin'][1]:.3f} | {show(res['p3_margin_change'])} | "
                     f"{res['margin_over_change'][0]:.2f} / {res['margin_over_change'][1]:.2f} | {verdict} |")
        descr.append(f"- {models.PAIR_LABELS[arch]}: bump at 16 pixels {pts(res['bump16_original'])} original, {pts(res['bump16_new'])} new, "
                     f"original minus new {pts(res['bump16_original_minus_new'])} points; flip rate between neighbouring windows "
                     f"{old['flip_rate']:.3f} / {new['flip_rate']:.3f}; AUC of margin/change for a flip {old['auc']:.3f} / {new['auc']:.3f}; "
                     f"flips violating the margin bound {res['p4_flips_violating_bound']}"
                     + (f"; device against float64 CPU {max(res['device_vs_cpu_float64']):.1e} of the logit spread" if res["device_vs_cpu_float64"] else "") + ".")
        res["raw"] = {"logit_change_1px": [float(old["d1"].mean()), float(new["d1"].mean())],
                      "between_image_distance": [float(old["between"].mean()), float(new["between"].mean())],
                      "margin": [float(old["margin"].mean()), float(new["margin"].mean())]}
        strata = {"both correct": old["correct"] & new["correct"], "both wrong": ~old["correct"] & ~new["correct"],
                  "only new correct": ~old["correct"] & new["correct"], "only original correct": old["correct"] & ~new["correct"]}
        diff = new["small"] - old["small"]
        res["strata"] = {k: {"n": int(v.sum()), "mean_change": float(diff[v].mean()) if v.any() else None,
                             "contribution": float(diff[v].sum() / n)} for k, v in strata.items()}
        raw_lines.append(f"- {models.PAIR_LABELS[arch]}: raw one-pixel logit change {res['raw']['logit_change_1px'][0]:.2f} / {res['raw']['logit_change_1px'][1]:.2f}; "
                         f"raw between-image distance {res['raw']['between_image_distance'][0]:.1f} / {res['raw']['between_image_distance'][1]:.1f}; "
                         f"raw margin {res['raw']['margin'][0]:.2f} / {res['raw']['margin'][1]:.2f}.")
        strata_lines.append(f"- {models.PAIR_LABELS[arch]}: " + "; ".join(
            f"{k} n = {v['n']}, change {100 * v['mean_change']:+.1f}, contribution {100 * v['contribution']:+.1f}" for k, v in res["strata"].items())
            + f" (total {100 * diff.mean():+.1f} points).")
        ft = res["flip_transfer"]
        calib.append(f"- {models.PAIR_LABELS[arch]}: predicted {ft['predicted']:.3f}, actual {ft['actual']:.3f}, "
                     f"{ft['actual_over_predicted']:.2f} times as often ({ft['ci95'][0]:.2f} to {ft['ci95'][1]:.2f}; "
                     f"{res['flip_transfer_10_bins']:.2f} with 10 bins); AUC for a flip from the margin alone "
                     f"{old['auc_margin_alone']:.3f} / {new['auc_margin_alone']:.3f}.")
    # description, not a test: does consistency follow the margin measured in one-pixel logit changes?
    xs = [v for r in out["pairs"].values() for v in r["margin_over_change"]]
    ys = [v for r in out["pairs"].values() for v in r["c_small"]]
    rho10 = stats.spearmanr(xs, ys)
    out["spearman_margin_over_change_vs_c_small"] = {"n_checkpoints": len(xs), "rho": float(rho10.statistic), "p": float(rho10.pvalue)}
    descr.append(f"- Over the {len(xs)} CNN checkpoints of the table, mean consistency and the margin in units of the one-pixel logit change "
                 f"have rank correlation {rho10.statistic:.2f} (Spearman; checkpoints are not independent, and this was computed after seeing the table).")
    others = [m for m in ("resnet50_aa", "vit_b_16") if e6_arr is not None and f"{m}/pred" in e6_arr]
    if others:
        for m in others:
            o = load(m)
            xs.append(float(o["margin"].mean() / o["d1"].mean()))
            ys.append(float(o["small"].mean()))
            if e6_arr is not None and "resnet50_v1/pred" in e6_arr:
                ft = flip_transfer(load("resnet50_v1"), o)
                ft["actual_over_predicted_10_bins"] = flip_transfer(load("resnet50_v1"), o, bins=10, n_boot=1)["actual_over_predicted"]
                out.setdefault("flip_transfer_vs_resnet50_original", {})[m] = dict(ft, auc_margin_alone=o["auc_margin_alone"], auc=o["auc"])
                if m == "resnet50_aa":
                    raw_lines.append(f"- ResNet-50, anti-aliased (against the original): raw one-pixel logit change {o['d1'].mean():.2f}; "
                                     f"raw between-image distance {o['between'].mean():.1f}; raw margin {o['margin'].mean():.2f}.")
                calib.append(f"- {models.LABELS.get(m, m)} against the original ResNet-50: predicted {ft['predicted']:.3f}, actual {ft['actual']:.3f}, "
                             f"{ft['actual_over_predicted']:.2f} times as often ({ft['ci95'][0]:.2f} to {ft['ci95'][1]:.2f}); "
                             f"AUC for a flip from margin / change {o['auc']:.3f}, from the margin alone {o['auc_margin_alone']:.3f}.")
        rho12 = stats.spearmanr(xs, ys)
        out["spearman_with_antialiased_and_vit"] = {"n_checkpoints": len(xs), "rho": float(rho12.statistic), "p": float(rho12.pvalue)}
        descr.append(f"- With the anti-aliased ResNet-50 and ViT-B/16 added ({len(xs)} checkpoints) the rank correlation is {rho12.statistic:.2f}.")
    control, ctrl_lines = {}, []
    for v in ("v1", "v2"):
        base = f"resnet50_{v}"
        for arch in models.PAIRS:
            other = f"{arch}_{v}"
            if arch == "resnet50" or base not in loaded or other not in loaded:
                continue
            ft = flip_transfer(loaded[base], loaded[other])
            control[f"{base}->{other}"] = ft
            ctrl_lines.append(f"- {models.LABELS.get(other, other)} against {models.LABELS.get(base, base)}: "
                              f"{ft['actual_over_predicted']:.2f} ({ft['ci95'][0]:.2f} to {ft['ci95'][1]:.2f})")
    out["flip_transfer_same_recipe_control"] = control
    if control:
        vals = [c["actual_over_predicted"] for c in control.values()]
        out["flip_transfer_same_recipe_range"] = [min(vals), max(vals)]
    fresh = {a: r for a, r in out["pairs"].items() if r["new_checkpoint_for_e11"]}
    held = [a for a, r in fresh.items() if r["p1"] and r["p2"] and r["p3"]]
    out["new_pairs"] = len(fresh)
    out["new_pairs_with_p1_p2_p3"] = len(held)
    out["per_rule"] = {f"p{i}": sum(r[f"p{i}"] for r in fresh.values()) for i in (1, 2, 3)}
    out["p4_violations_total"] = sum(r["p4_flips_violating_bound"] for r in out["pairs"].values())
    out["bonferroni_12_changes_a_verdict"] = bool(any(r["bonferroni_12_verdicts"] != [r["p1"], r["p2"], r["p3"]] for r in fresh.values()))
    out["replicated"] = bool(fresh and len(held) >= 3)
    out["general_across_tested_cnns"] = bool(fresh and len(held) == len(fresh) == 4)
    lines += ["", "Description (no rule):", ""] + descr + ["",
              "Is margin / one-pixel logit change a common scale across checkpoints? (post hoc, added 14 Dec 2026 after an independent review; no rule). "
              "Predicted: the flip rate between neighbouring windows that the new checkpoint would have if, at each value of margin / logit change "
              "(20 quantile bins), it flipped as often as the original. Interval: bootstrap over images (1,000 resamples).", ""] + calib + ["",
              "Control for the calibration (post hoc, added 14 Dec 2026 after a referee report): the same comparison between architectures "
              "trained with the same recipe, ResNet-50 as the reference.", ""] + ctrl_lines + ["",
              "Raw values, without normalisation (post hoc, added 14 Dec 2026 after a referee report), original / new recipe. "
              "The new recipes shrink the whole logit scale, so raw changes and margins are not comparable across recipes; "
              "r(1) and margin / between-image distance divide by that scale, margin / logit change is free of it.", ""] + raw_lines + ["",
              "Change in mean consistency over shifts 1 to 8 (points) by correctness at the centre window (post hoc, added 14 Dec 2026). "
              "Contribution = sum of the change over the stratum / all images; the four contributions add up to the total.", ""] + strata_lines + ["",
              f"New pairs: {len(fresh)}. P1 holds in {out['per_rule']['p1']}, P2 in {out['per_rule']['p2']}, P3 in {out['per_rule']['p3']}; "
              f"all three in {len(held)} ({', '.join(models.PAIR_LABELS[a] for a in held) or 'none'}). "
              f"P4: {out['p4_violations_total']} flips violate the margin bound. "
              f"Verdict by the rule fixed in advance: {'replicated' if out['replicated'] else 'NOT replicated'} "
              f"(at least three of four), {'general' if out['general_across_tested_cnns'] else 'not general'} across the tested CNNs (all four).", "",
              "Multiple tests (post hoc, added 14 Dec 2026 after an independent review): the intervals above are not corrected. With Bonferroni intervals "
              "for the 12 tests of E11 (level 1 - 0.05/12, 20,000 resamples) the lower bounds of P1 are "
              + ", ".join(f"{models.PAIR_LABELS[a]} {100 * r['bonferroni_12_lower_bounds'][0]:+.1f} points" for a, r in fresh.items())
              + f"; {'a verdict changes' if out['bonferroni_12_changes_a_verdict'] else 'no verdict of P1 to P3 changes'}.", ""]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    args = p.parse_args()
    res = Path(args.results)
    lines, summary = ["# Results: shift invariance without training", ""], {}
    norm_a = np.load(res / "between_a.npz") if (res / "between_a.npz").exists() else None
    norm_b = np.load(res / "between_b.npz") if (res / "between_b.npz").exists() else None
    lines += ["Normaliser of r and of the margin in E3, E4 and E6: " +
              ("mean logit distance to all other images (between_a.npz)." if norm_a is not None else
               "distance to the image of the neighbouring class (biased low; run between_all_pairs.py)."), ""]
    if (res / "e1.json").exists():
        summary["e1"] = e1_analysis(json.load(open(res / "e1.json")), lines)
    if (res / "e2.json").exists():
        summary["e2"] = e2_analysis(json.load(open(res / "e2.json")), lines)
    if (res / "e3.json").exists():
        e3 = json.load(open(res / "e3.json"))
        for r in e3["runs"]:
            if r["condition"] == "circular_float64":
                r["r"] = {str(k): v for k, v in r["r"].items()}
        summary["e3"] = e3_analysis(e3, np.load(res / "e3.npz"), lines, norm_a)
    if (res / "e5.json").exists():
        summary["e5"] = e5_analysis(json.load(open(res / "e5.json")), lines)
    if (res / "e10.json").exists():
        summary["e10"] = e10_analysis(json.load(open(res / "e10.json")), lines)
    if (res / "e6.json").exists():
        summary["e6"] = e6_analysis(json.load(open(res / "e6.json")), np.load(res / "e6.npz"), lines, norm_a)
        # replications of E6: a disjoint sample of images (e6b) and vertical instead of horizontal shifts (e6v)
        runs = {"original sample, horizontal": summary["e6"]}
        for tag, name in (("e6b", "disjoint sample, horizontal"), ("e6v", "original sample, vertical")):
            if (res / f"{tag}.json").exists():
                runs[name] = e6_analysis(json.load(open(res / f"{tag}.json")), np.load(res / f"{tag}.npz"), [],
                                         norm_b if tag == "e6b" else norm_a)
                summary[tag] = runs[name]
        if len(runs) > 1:
            def cell(e, scale=100.0, digits=1):
                return f"{scale * e['value']:+.{digits}f} ({scale * e['ci95'][0]:+.{digits}f} to {scale * e['ci95'][1]:+.{digits}f})"
            rows = [("H3: recipe effect on mean c, shifts 1 to 8 (points)", lambda o: cell(o["h3"]["recipe"])),
                    ("H3: anti-aliasing effect (points)", lambda o: cell(o["h3"]["anti_aliasing"])),
                    ("H3: size of recipe effect minus size of anti-aliasing effect (points)", lambda o: cell(o["h3"]["abs_recipe_minus_abs_anti_aliasing"])),
                    ("H5a: bump at 16 pixels, original ResNet-50 (points)", lambda o: cell(o["h5"]["resnet50_v1"]["bump16"])),
                    ("H5b: bump, original minus new recipe (points)", lambda o: cell(o["h5"]["v1_minus_v2_bump16"])),
                    ("H6: ViT-B/16, c(8) minus c(16) (points)", lambda o: cell(o["h6"]["c8_minus_c16"])),
                    ("H7: change in r(1), anti-aliased", lambda o: cell(o["h7"]["r1_aa_minus_v1"], 1.0, 3)),
                    ("H7: change in r(1), new recipe", lambda o: cell(o["h7"]["r1_v2_minus_v1"], 1.0, 3)),
                    ("H7: change in margin, new recipe", lambda o: cell(o["h7"]["margin_v2_minus_v1"], 1.0, 3)),
                    ("H7: flips violating the margin bound", lambda o: str(sum(m["flips_violating_bound"] for m in o["models"].values())))]
            lines += ["## Replications of E6", "", "| Quantity | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
            for name, fn in rows:
                lines.append(f"| {name} | " + " | ".join(fn(o) for o in runs.values()) + " |")
            verdicts = {name: {"h3": o["h3"].get("supported"), "h5a": o["h5"].get("supported_signature"),
                               "h5b": o["h5"].get("supported_flattening"), "h6": o.get("h6", {}).get("supported"),
                               "h7": o.get("h7", {}).get("supported")} for name, o in runs.items()}
            summary["replication_verdicts"] = verdicts
            lines += ["", "Verdicts per run (True = supported or not rejected): " +
                      "; ".join(f"{n}: {v}" for n, v in verdicts.items()), ""]
    if (res / "e11.json").exists():
        summary["e11"] = e11_analysis(json.load(open(res / "e11.json")), np.load(res / "e11.npz"),
                                      np.load(res / "e6.npz") if (res / "e6.npz").exists() else None, norm_a, lines)
    extra = res / "e7_e8_e9_summary.md"
    if extra.exists():  # written by the E7-E9 scripts' own run; included so that this file holds every reported number
        lines += ["", extra.read_text().strip(), ""]
    json.dump(summary, open(res / "summary.json", "w"), indent=1)
    (res / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
