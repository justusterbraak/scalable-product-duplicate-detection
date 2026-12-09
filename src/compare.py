"""Comparison of the LSH methods: table and paired t-tests.

Usage: python src/compare.py
"""

import csv
from collections import defaultdict

import numpy as np
from scipy import stats

from evaluate import results_path
from plots import code_blocking

METHODS = [  # variant, label
    ("train_final", "Shingles (ours)"),
    ("train_msmp_final", "MSMP model words"),
    ("train_msmp_plus_final", "MSMP+ model words"),
    ("train_hyperplanes_final", "Shingles, hyperplanes"),
]
ROBUSTNESS = [("train_mincleaning_final", "Shingles, minimal cleaning")]
REFERENCE_LABEL = "blocking on model codes (no LSH)"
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
        print(f"\nReference without LSH, {REFERENCE_LABEL}: fraction "
              f"{reference['fraction']:.4f}, PC {reference['pc']:.3f}, F1 {reference['cls_f1']:.3f}")


if __name__ == "__main__":
    variants = METHODS + ROBUSTNESS
    print_table(variants, code_blocking(METHODS[0][0]))
    print_tests(variants, print_paired(variants))
