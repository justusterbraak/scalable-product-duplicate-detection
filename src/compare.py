"""Comparison of the LSH methods: table, paired t-tests and figure 2.

Usage: python src/compare.py
"""

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy import stats

from evaluate import RESULTS_DIR, results_path
from plots import AXIS, GRID, INK, load_operating_point, percent

METHODS = [  # variant, label, color, marker
    ("train_final", "Shingles (ours)", "#2a78d6", "o"),
    ("train_msmp_final", "MSMP model words", "#eb6834", "s"),
    ("train_msmp_plus_final", "MSMP+ model words", "#1baf7a", "^"),
    ("train_hyperplanes_final", "Shingles, hyperplanes", "#eda100", "D"),
]
ROBUSTNESS = [("train_mincleaning_final", "Shingles, minimal cleaning")]
REFERENCE_LABEL = "Blocking on model\ncodes (no LSH)"
FRACTIONS = [0.005, 0.01, 0.02, 0.05]
PAIRED_FRACTIONS = [0.001, 0.002, 0.005, 0.01]


def mean_curve(variant):
    by_r = defaultdict(list)
    with open(results_path("bootstrap_results", variant)) as f:
        for row in csv.DictReader(f):
            by_r[int(row["r"])].append(row)
    curve = [{k: np.mean([float(row[k]) for row in rows]) for k in ("fraction", "pc", "cls_f1")}
             for rows in by_r.values()]
    return sorted(curve, key=lambda p: p["fraction"])


def at_fraction(curve, key, fraction):
    fractions = np.log([max(p["fraction"], 1e-9) for p in curve])
    values = [p[key] for p in curve]
    if np.log(fraction) < fractions[0] or np.log(fraction) > fractions[-1]:
        return float("nan")
    return float(np.interp(np.log(fraction), fractions, values))


def bootstrap_curves(variant):
    by_seed = defaultdict(list)
    with open(results_path("bootstrap_results", variant)) as f:
        for row in csv.DictReader(f):
            by_seed[row["seed"]].append({k: float(row[k]) for k in ("fraction", "pc", "cls_f1")})
    return {seed: sorted(curve, key=lambda p: p["fraction"]) for seed, curve in by_seed.items()}


def print_paired(variants):
    """Paired t-tests per bootstrap."""
    ours_variant, ours_label, *_ = variants[0]
    ours = bootstrap_curves(ours_variant)
    p_values = []
    print(f"\nPaired per bootstrap: method minus {ours_label}, at the same fraction of comparisons")
    print(f"{'method':28s}{'fraction':>9s}   PC diff mean (sd)      p   F1 diff mean (sd)      p"
          f"    n   better (PC, F1)")
    for variant, label, *_ in variants[1:]:
        if not results_path("bootstrap_results", variant).exists():
            continue
        other = bootstrap_curves(variant)
        for fraction in PAIRED_FRACTIONS:
            diffs = {key: np.array([at_fraction(other[s], key, fraction)
                                    - at_fraction(ours[s], key, fraction)
                                    for s in ours if s in other])
                     for key in ("pc", "cls_f1")}
            valid = ~np.isnan(diffs["pc"]) & ~np.isnan(diffs["cls_f1"])
            if valid.sum() < 2:
                continue
            pc, f1 = diffs["pc"][valid], diffs["cls_f1"][valid]
            p_pc = stats.ttest_1samp(pc, 0.0).pvalue
            p_f1 = stats.ttest_1samp(f1, 0.0).pvalue
            p_values += [p_pc, p_f1]
            print(f"{label:28s}{fraction:9.3%}   {pc.mean():+.3f} ({pc.std(ddof=1):.3f})  {p_pc:.4f}   "
                  f"{f1.mean():+.3f} ({f1.std(ddof=1):.3f})  {p_f1:.4f}   {valid.sum():3d}   "
                  f"{np.sum(pc > 0)}, {np.sum(f1 > 0)}")
    return p_values


def print_tests(variants, p_values, alpha=0.05):
    """Operating point vs all pairs, Bonferroni."""
    with open(results_path("operating_point", variants[0][0])) as f:
        points = list(csv.DictReader(f))
    diff = np.array([float(p["cls_f1"]) - float(p["no_lsh_f1"]) for p in points])
    p = stats.ttest_1samp(diff, 0.0).pvalue
    n_tests = len(p_values) + 1
    level = alpha / n_tests
    print(f"\nOperating point minus all pairs (F1): {diff.mean():+.3f} ({diff.std(ddof=1):.3f}), "
          f"p {p:.4f}, n {len(diff)}")
    print(f"Bonferroni: {n_tests} tests, level {alpha} / {n_tests} = {level:.5f}; "
          f"significant: {sum(q < level for q in p_values + [p])}")


def summary_row(variant):
    with open(results_path("no_lsh_results", variant)) as f:
        all_pairs = np.mean([float(row["f1"]) for row in csv.DictReader(f)])
    with open(results_path("operating_point", variant)) as f:
        points = list(csv.DictReader(f))
    return all_pairs, np.mean([float(p["fraction"]) for p in points]), np.mean(
        [float(p["cls_f1"]) for p in points])


def code_blocking(variant):
    path = results_path("code_blocking", variant)
    if not path.exists():
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.mean([float(row[k]) for row in rows]) for k in ("fraction", "pc", "cls_f1")}


def print_table(variants, reference):
    header = "".join(f"  PC@{f:.1%}" for f in FRACTIONS) + "".join(f"  F1@{f:.1%}" for f in FRACTIONS)
    print(f"{'method':28s}{header}   F1 all pairs   operating point: fraction  F1")
    for variant, label, *_ in variants:
        if not results_path("bootstrap_results", variant).exists():
            print(f"{label:28s}  (no results yet)")
            continue
        curve = mean_curve(variant)
        pcs = "".join(f"  {at_fraction(curve, 'pc', f):7.3f}" for f in FRACTIONS)
        f1s = "".join(f"  {at_fraction(curve, 'cls_f1', f):7.3f}" for f in FRACTIONS)
        all_pairs, op_fraction, op_f1 = summary_row(variant)
        print(f"{label:28s}{pcs}{f1s}   {all_pairs:12.3f}   {op_fraction:24.4f}  {op_f1:.3f}")
    print("(nan: this fraction is outside the range of LSH settings of that method)")
    if reference:
        print(f"\nReference without LSH, {REFERENCE_LABEL.lower().replace(chr(10), ' ')}: fraction "
              f"{reference['fraction']:.4f}, PC {reference['pc']:.3f}, F1 {reference['cls_f1']:.3f}")


def plot(variants, reference, all_pairs):
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.75), sharex=True)
    for ax, (key, title) in zip(axes, [("pc", "Pair completeness"), ("cls_f1", "F1-measure")]):
        for variant, label, color, marker in variants:
            curve = mean_curve(variant)
            ax.plot([p["fraction"] for p in curve], [p[key] for p in curve], color=color,
                    linewidth=1.5, marker=marker, markersize=3, label=label)
            op = load_operating_point(variant)
            ax.plot([op["fraction"]], [op[key]], linestyle="none", marker="o", markersize=8,
                    markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.2)
        if reference:
            ax.plot([reference["fraction"]], [reference[key]], color=INK, linestyle="none",
                    marker="x", markersize=5, markeredgewidth=1.2, label=REFERENCE_LABEL)
        ax.set_title(title, color=INK, fontsize=8, loc="left")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2]))
        ax.xaxis.set_major_formatter(FuncFormatter(percent))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK, labelsize=6.5, length=2)
    axes[1].axhline(all_pairs, color=INK, linewidth=0.8, linestyle="--")
    axes[1].annotate("all pairs", (0.02, all_pairs),
                     xycoords=("axes fraction", "data"), color=INK, fontsize=6, va="bottom")
    fig.text(0.385, 0.02, "Fraction of comparisons (log scale)", color=INK, fontsize=7.5, ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], linestyle="none", marker="o", markersize=8,
                              markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2))
    labels.append("Operating point")
    fig.legend(handles, labels, loc="center right", ncol=1, frameon=False, fontsize=7,
               labelcolor=INK)
    fig.subplots_adjust(left=0.07, right=0.70, bottom=0.21, top=0.88, wspace=0.28)  # legend at the side
    path = RESULTS_DIR / "comparison_lsh_methods_final.pdf"
    fig.savefig(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    variants = METHODS + ROBUSTNESS
    methods = METHODS
    reference = code_blocking(methods[0][0])
    print_table(variants, reference)
    print_tests(variants, print_paired(variants))
    # paper figure without hyperplanes
    plot([m for m in methods if results_path("bootstrap_results", m[0]).exists()
          and "hyperplanes" not in m[0]], reference, summary_row(methods[0][0])[0])
