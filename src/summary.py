"""Averaged results.

Usage: python src/summary.py [--minimal-cleaning] [--hyperplanes | --msmp | --msmp-plus]
                             [--no-filter | --no-code-rule]
"""

import csv
import sys
from collections import Counter, defaultdict

import numpy as np

from evaluate import parse_variant, results_path


def read_csv(name, variant):
    with open(results_path(name, variant)) as f:
        return list(csv.DictReader(f))


def config_label(row):
    similarity = "no_similarity" if float(row["threshold"]) > 1 else row["similarity"]
    rules = [name for name in ("code_rule", "shop_rule", "clustering") if row.get(name) == "True"]
    if row.get("code_rule") == "True" and row.get("code_min_length"):
        rules[0] = f"code_rule({row['code_min_length']})"
    return "+".join([similarity] + rules)


def print_summary(variant="train_final"):
    by_r = defaultdict(list)
    for row in read_csv("bootstrap_results", variant):
        by_r[int(row["r"])].append(row)
    no_lsh_rows = read_csv("no_lsh_results", variant)
    no_lsh = {row["seed"]: float(row["f1"]) for row in no_lsh_rows}

    print(f"Averages over {len(no_lsh)} bootstraps (test products, variant: {variant})")
    print("    r     b   fraction     PQ      PC     F1*    F1 (sd)        "
          "F1 - F1 all pairs: mean (se)  zero in")
    for r, rows in sorted(by_r.items()):
        mean = {k: np.mean([float(row[k]) for row in rows])
                for k in ["fraction", "pq", "pc", "f1_star", "cls_f1"]}
        f1_sd = np.std([float(row["cls_f1"]) for row in rows], ddof=1)
        diff = np.array([float(row["cls_f1"]) - no_lsh[row["seed"]] for row in rows])
        diff_se = np.std(diff, ddof=1) / np.sqrt(len(diff))
        zero = int(np.sum(np.isclose(diff, 0)))
        print(f"{r:5d} {rows[0]['b']:>5}   {mean['fraction']:8.4f}   {mean['pq']:.4f}  "
              f"{mean['pc']:.3f}  {mean['f1_star']:.4f}  {mean['cls_f1']:.3f} ({f1_sd:.3f})   "
              f"{diff.mean():+.3f} ({diff_se:.3f})         {zero:2d}/{len(diff)}")
    values = list(no_lsh.values())
    print(f"    without LSH (fraction 1.0): F1 {np.mean(values):.3f} ({np.std(values, ddof=1):.3f})")
    print("'zero in' = number of bootstraps where LSH gives exactly the same F1 as all pairs")

    # operating point
    points = read_csv("operating_point", variant)
    fraction = np.array([float(p["fraction"]) for p in points])
    f1 = np.array([float(p["cls_f1"]) for p in points])
    diff = f1 - np.array([float(p["no_lsh_f1"]) for p in points])
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
    print(f"\nOperating point chosen on train (chosen r: "
          f"{dict(sorted(Counter(int(p['r']) for p in points).items()))})")
    print(f"  fraction of comparisons {fraction.mean():.4f} (se {se(fraction):.4f}), "
          f"PC {np.mean([float(p['pc']) for p in points]):.3f}, F1 {f1.mean():.3f}, "
          f"F1 - F1 all pairs {diff.mean():+.3f} (se {se(diff):.3f})")

    # tuned choices
    configs = Counter(config_label(row) for rows in by_r.values() for row in rows)
    print(f"\nChosen classifier configurations (all r, all bootstraps): {dict(configs)}")
    print(f"Chosen for all pairs: {dict(Counter(config_label(row) for row in no_lsh_rows))}")
    print("Chosen shingling per bootstrap (k, within words, max_df): "
          f"{[(row['k'], row['within_words'], row['max_df']) for row in by_r[min(by_r)]]}")


if __name__ == "__main__":
    *_, variant = parse_variant(sys.argv[1:])
    print_summary(variant)
