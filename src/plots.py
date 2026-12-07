"""Figure 1: PQ, PC, F1* and F1.

Usage: python src/plots.py [--minimal-cleaning] [--hyperplanes | --msmp | --msmp-plus]
                           [--no-filter | --no-code-rule]
"""

import csv
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from evaluate import parse_variant, RESULTS_DIR, results_path

LINE = "#2a78d6"
INK = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

PANELS = [("pq", "Pair quality"), ("pc", "Pair completeness"),
          ("f1_star", "F1*-measure"), ("cls_f1", "F1-measure")]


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


def percent(v, _):
    return f"{100 * v:g}%"


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=8, loc="left")
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=6.5, length=2)


def plot_measures(curves, no_lsh, op, path_stem):
    x = np.array([p["fraction"] for p in curves])

    fig, axes = plt.subplots(1, 4, figsize=(4.8, 1.75), sharex=True)
    for ax, (key, title) in zip(axes.flat, PANELS):
        y = np.array([p[key] for p in curves])
        sd = np.array([p[key + "_sd"] for p in curves])
        ax.fill_between(x, np.clip(y - sd, 0, None), y + sd, color=LINE, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=LINE, linewidth=1.5, marker="o", markersize=2.5)
        style(ax, title)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(percent))
        ax.set_ylim(bottom=0)

    # r labels
    first, last = curves[0], curves[-1]
    pq_ax = axes[0]
    pq_ax.annotate(f"r = {first['r']}", (first["fraction"], first["pq"]), xytext=(-3, -7),
                   textcoords="offset points", color=INK, fontsize=6, va="top")
    pq_ax.annotate(f"r = {last['r']}", (last["fraction"], last["pq"]), xytext=(0, 9),
                   textcoords="offset points", color=INK, fontsize=6, ha="center")
    peak = max(curves, key=lambda p: p["f1_star"])
    axes[2].annotate(f"r = {peak['r']}", (peak["fraction"], peak["f1_star"]), xytext=(0, 5),
                     textcoords="offset points", color=INK, fontsize=6, ha="center")

    # upper limit of PC (r = 1: every pair with a shared kept shingle)
    pc_ax = axes[1]
    limit = max(p["pc"] for p in curves)
    pc_ax.axhline(limit, color=INK, linewidth=0.8, linestyle="--")
    pc_ax.text(x.min(), limit, f"limit {limit:.2f}", color=INK, fontsize=6, va="bottom")
    pc_ax.set_ylim(0, 1)

    f1_ax = axes[-1]
    f1_ax.axhline(no_lsh, color=INK, linewidth=0.8, linestyle="--")
    f1_ax.text(x.min(), no_lsh, f"all pairs {no_lsh:.2f}", color=INK, fontsize=6, va="bottom")
    f1_ax.set_ylim(0, 1)

    # operating point
    for ax, key in [(pc_ax, "pc"), (f1_ax, "cls_f1")]:
        ax.plot([op["fraction"]], [op[key]], linestyle="none", marker="o", markersize=7,
                markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1)
        ax.annotate("operating\npoint", (op["fraction"], op[key]), xytext=(0.97, 0.3),
                    textcoords="axes fraction", color=INK, fontsize=6, ha="right", va="top",
                    arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.6, "shrinkB": 4})

    fig.supxlabel("Fraction of comparisons (log scale)", color=INK, fontsize=7.5, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(RESULTS_DIR / f"{path_stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    *_, variant = parse_variant(sys.argv[1:])
    stem = f"measures_vs_fraction_log_{variant}"
    plot_measures(load_curves(variant), load_no_lsh_f1(variant), load_operating_point(variant), stem)
    print(f"Saved {RESULTS_DIR / stem}.pdf")
