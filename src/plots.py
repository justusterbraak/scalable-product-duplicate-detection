"""Figure 1: PQ, PC, F1* and F1 of our shingles and the MSMP and MSMP+ model words.

Usage: python src/plots.py
"""

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from evaluate import RESULTS_DIR, results_path

INK = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

METHODS = [  # variant, label, color, marker
    ("train_final", "Shingles (ours)", "#2a78d6", "o"),
    ("train_msmp_final", "MSMP\nmodel words", "#eb6834", "s"),
    ("train_msmp_plus_final", "MSMP+\nmodel words", "#1baf7a", "^"),
]
PANELS = [("pq", "Pair quality"), ("pc", "Pair completeness"),
          ("f1_star", "F1*-measure"), ("cls_f1", "F1-measure")]
X_MAX = 0.02   # MSMP continues to about 6%


def load_curves(variant):
    keys = ["fraction"] + [k for k, _ in PANELS]
    by_r = defaultdict(list)
    with open(results_path("bootstrap_results", variant)) as f:
        for row in csv.DictReader(f):
            by_r[int(row["r"])].append({k: float(row[k]) for k in keys})
    curves = []
    for r, rows in sorted(by_r.items()):
        point = {"r": r}
        for key in keys:
            values = [row[key] for row in rows]
            point[key], point[key + "_sd"] = np.mean(values), np.std(values, ddof=1)
        curves.append(point)
    return sorted(curves, key=lambda p: p["fraction"])


def load_no_lsh_f1(variant):
    with open(results_path("no_lsh_results", variant)) as f:
        return np.mean([float(row["f1"]) for row in csv.DictReader(f)])


def load_operating_point(variant):
    with open(results_path("operating_point", variant)) as f:
        rows = list(csv.DictReader(f))
    return {k: np.mean([float(row[k]) for row in rows]) for k in ("fraction", "pc", "cls_f1")}


def code_blocking(variant):
    path = results_path("code_blocking", variant)
    if not path.exists():
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.mean([float(row[k]) for row in rows]) for k in ("fraction", "pc", "cls_f1")}


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    ax.set_xlim(0, X_MAX)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=7.5, length=2)


def plot_measures():
    ours = METHODS[0][0]
    curves = {variant: load_curves(variant) for variant, *_ in METHODS}
    op = load_operating_point(ours)
    reference = code_blocking(ours)

    fig, axes = plt.subplots(2, 2, figsize=(4.8, 2.9), sharex=True)
    for ax, (key, title) in zip(axes.flat, PANELS):
        for variant, label, color, marker in METHODS:
            if variant != ours and key not in ("pc", "cls_f1"):
                continue   # their mean PQ per r mixes bootstraps with very different filters
            x = np.array([p["fraction"] for p in curves[variant]])
            y = np.array([p[key] for p in curves[variant]])
            if variant == ours:   # band of one standard deviation
                sd = np.array([p[key + "_sd"] for p in curves[variant]])
                ax.fill_between(x, np.clip(y - sd, 0, None), y + sd, color=color, alpha=0.15,
                                linewidth=0)
            ax.plot(x, y, color=color, linewidth=1.4, marker=marker, markersize=2.5, label=label)
        if key in ("pc", "cls_f1"):
            ax.plot([op["fraction"]], [op[key]], linestyle="none", marker="o", markersize=7,
                    markerfacecolor="none", markeredgecolor=METHODS[0][2], markeredgewidth=1.1)
            ax.plot([reference["fraction"]], [reference[key]], color=INK, linestyle="none",
                    marker="x", markersize=5, markeredgewidth=1.2,
                    label="Blocking on\nmodel codes\n(no LSH)")
            ax.set_ylim(0, 1)
        else:
            ax.set_ylim(bottom=0)
        style(ax, title)

    # upper limit of PC (r = 1: every pair with a shared kept shingle) and F1 of all pairs
    limit = max(p["pc"] for p in curves[ours])
    all_pairs = load_no_lsh_f1(ours)
    for ax, value, text in [(axes[0, 1], limit, f"limit {limit:.2f}"),
                            (axes[1, 1], all_pairs, f"all pairs {all_pairs:.2f}")]:
        ax.axhline(value, color=INK, linewidth=0.8, linestyle="--")
        ax.text(0.06 * X_MAX, value, text, color=INK, fontsize=7, va="bottom")

    handles, labels = axes[1, 1].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="none",
                              markeredgecolor=METHODS[0][2], markeredgewidth=1.1))
    labels.append("Operating point")
    fig.legend(handles, labels, loc="center right", frameon=False, fontsize=7.5, labelcolor=INK,
               handletextpad=0.4, labelspacing=0.9)
    fig.text(0.40, 0.02, "Fraction of comparisons", color=INK, fontsize=8.5, ha="center")
    fig.subplots_adjust(left=0.08, right=0.76, top=0.93, bottom=0.13, hspace=0.35, wspace=0.30)
    path = RESULTS_DIR / "measures_vs_fraction_final.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(f"Saved {plot_measures()}")
