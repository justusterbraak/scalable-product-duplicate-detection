"""Scaling check: candidate pairs on random subsets of the products.

Compares the frequency limit as a fraction (delta = 0.005) with a fixed limit (at most five
products), for k = 5 across words and m = 600, on 10 random subsets per size.

Usage: python src/scaling.py
"""

import numpy as np

from cleaning import clean_products
from data import load_products, true_duplicate_pairs
from lsh import lsh_candidate_pairs
from minhash import minhash_signatures
from representation import build_shingle_sets

SIZES = [400, 800, 1200]
REPEATS = 10
FILTERS = [("fraction 0.005", lambda n: 0.005), ("fixed 5", lambda n: 5 / n)]


def candidates_and_pc(products, max_df, r, seed):
    sets = build_shingle_sets([p["clean_title"] for p in products], 5, max_df, within_words=False)
    candidates = lsh_candidate_pairs(minhash_signatures(sets, 600, seed), 600 // r, r)
    duplicates = true_duplicate_pairs(products)
    return len(candidates), len(candidates & duplicates) / len(duplicates)


if __name__ == "__main__":
    products = clean_products(load_products())
    n_all = len(products)
    print(f"{'filter':16s}{'n':>6s}{'r':>3s}{'candidates':>12s}{'per product':>13s}"
          f"{'fraction':>10s}{'PC':>7s}")
    for name, max_df in FILTERS:
        for n in SIZES + [n_all]:
            for r in [1, 2]:
                runs = []
                for seed in range(REPEATS if n < n_all else 1):
                    subset = np.sort(np.random.default_rng(seed).choice(n_all, n, replace=False))
                    runs.append(candidates_and_pc([products[i] for i in subset], max_df(n), r, seed))
                count, pc = np.mean(runs, axis=0)
                print(f"{name:16s}{n:6d}{r:3d}{count:12.0f}{count / n:13.2f}"
                      f"{count / (n * (n - 1) / 2):10.4f}{pc:7.3f}")
