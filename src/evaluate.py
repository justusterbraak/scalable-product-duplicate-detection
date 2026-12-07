"""Bootstrap evaluation (seeds 100-124).

Usage: python src/evaluate.py [--minimal-cleaning] [--hyperplanes | --msmp | --msmp-plus]
                              [--no-filter | --no-code-rule]
"""

import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from classify import (CONFIGS, code_features, model_codes, pair_features, predict, predict_pairs,
                      shingle_matrix, tfidf_vectors)
from cleaning import clean_products, minimal_clean_products
from data import load_products, true_duplicate_pairs
from hyperplanes import hyperplane_signatures
from model_words import REPRESENTATIONS
from lsh import band_settings, lsh_candidate_pairs, scalability_measures
from minhash import minhash_signatures
from representation import build_shingle_sets, filter_common

N_BOOTSTRAPS = 25
FIRST_SEED = 100                                    # seeds 100-124
N_HASHES = 600
MAX_R = 30
N_PLANES = 3000
HYPERPLANE_R = (8, 60)
MAX_DF_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
BASELINE_MAX_DF_GRID = MAX_DF_GRID + [1.0]         # 1.0 = no filter
K_GRID = [3, 4, 5]                    # shingle length
WITHIN_WORDS_GRID = [True, False]
CODE_MIN_LENGTH_GRID = [4, 5, 6]      # minimum code length
THRESHOLD_GRID = [round(t, 2) for t in np.arange(0.10, 1.0, 0.05)] + [1.01]  # 1.01 = similarity off
TUNE_FRACTIONS = [0.0025, 0.005, 0.01, 0.02, 0.05]
F1_TOLERANCE = 0.01   # operating point
ABLATIONS = {"--no-filter": "nofilter", "--no-code-rule": "nocoderule"}
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def bootstrap_split(n, rng):
    drawn = np.unique(rng.integers(0, n, size=n))
    test = np.setdiff1d(np.arange(n), drawn)
    return drawn.tolist(), test.tolist()


def lsh_curve(products, shingling, seed, reference=None, keep_candidates=True):
    """Candidates and measures for every (b, r)."""
    titles = [p["clean_title"] for p in products]
    reference_titles = None if reference is None else [p["clean_title"] for p in reference]
    if shingling["lsh"] == "hyperplanes":
        vectors = tfidf_vectors(titles, reference_titles, shingling["k"], shingling["within_words"])
        signatures = hyperplane_signatures(vectors, N_PLANES, seed)
        settings = [(b, r) for b, r in band_settings(N_PLANES)
                    if HYPERPLANE_R[0] <= r <= HYPERPLANE_R[1]]
    elif shingling["lsh"] in REPRESENTATIONS:          # MSMP / MSMP+ baselines
        make = REPRESENTATIONS[shingling["lsh"]]
        sets = filter_common([make(p) for p in products], shingling["max_df"],
                             None if reference is None else [make(p) for p in reference])
        signatures = minhash_signatures(sets, N_HASHES, seed)
        settings = [(b, r) for b, r in band_settings(N_HASHES) if r <= MAX_R]
    else:
        sets = build_shingle_sets(titles, shingling["k"], shingling["max_df"], reference_titles,
                                  shingling["within_words"])
        signatures = minhash_signatures(sets, N_HASHES, seed)
        settings = [(b, r) for b, r in band_settings(N_HASHES) if r <= MAX_R]
    duplicates = true_duplicate_pairs(products)

    curve = []
    for b, r in settings:
        candidates = lsh_candidate_pairs(signatures, b, r)
        curve.append({"b": b, "r": r, "candidates": candidates if keep_candidates else None,
                      **scalability_measures(candidates, duplicates, len(products))})
    return curve


def mean_pc_at_fractions(curve):
    points = sorted((c["fraction"], c["pc"]) for c in curve if c["fraction"] > 0)
    fractions, pcs = zip(*points)
    return float(np.mean([np.interp(np.log(f), np.log(fractions), pcs) for f in TUNE_FRACTIONS]))


def tune_shingling(train, seed, lsh="minhash"):
    """Tune k, within_words and max_df on train."""
    if lsh in REPRESENTATIONS:
        options = [{"lsh": lsh, "k": None, "within_words": None, "max_df": max_df}
                   for max_df in BASELINE_MAX_DF_GRID]
        scores = [mean_pc_at_fractions(lsh_curve(train, option, seed, keep_candidates=False))
                  for option in options]
        return options[int(np.argmax(scores))]
    max_dfs = MAX_DF_GRID if lsh == "minhash" else [None]
    options = [{"lsh": lsh, "k": k, "within_words": within, "max_df": max_df}
               for k in K_GRID for within in WITHIN_WORDS_GRID for max_df in max_dfs]
    scores = [mean_pc_at_fractions(lsh_curve(train, option, seed, keep_candidates=False))
              for option in options]
    return options[int(np.argmax(scores))]


class Classifier:
    def __init__(self, products, shingling, reference_titles=None):
        titles = [p["clean_title"] for p in products]
        k, within = shingling["k"], shingling["within_words"]
        self.products = products
        self.vectors = tfidf_vectors(titles, reference_titles, k, within)
        self.binary = shingle_matrix(titles, k, within)
        self.codes = {n: model_codes(titles, n) for n in CODE_MIN_LENGTH_GRID}
        self.shops = [p["shop"] for p in products]
        self.duplicates = true_duplicate_pairs(products)

    def features(self, pairs):
        base = pair_features(self.products, pairs, self.vectors, self.binary,
                             self.codes[CODE_MIN_LENGTH_GRID[0]])
        base["is_dup"] = np.array([pair in self.duplicates for pair in base["pairs"]], dtype=bool)
        return {n: {**base, **code_features(base["pairs"], self.codes[n])}
                for n in CODE_MIN_LENGTH_GRID}

    def f1(self, features_by_length, config, threshold):
        n = config["code_min_length"] or CODE_MIN_LENGTH_GRID[0]
        features = features_by_length[n]
        if config["clustering"]:
            predicted = predict_pairs(features, config, threshold, self.shops, self.codes[n])
            tp = len(predicted & self.duplicates)
            fp = len(predicted) - tp
        else:
            predicted = predict(features, config, threshold)
            tp = int(np.sum(predicted & features["is_dup"]))
            fp = int(np.sum(predicted)) - tp
        fn = len(self.duplicates) - tp
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    def tune(self, pairs, configs):
        """Best configuration and threshold on train."""
        features = self.features(pairs)
        configs = [{**c, "code_min_length": n} for c in configs
                   for n in (CODE_MIN_LENGTH_GRID if c["code_rule"] else [None])]
        options = [(self.f1(features, config, t), k, t)
                   for k, config in enumerate(configs) for t in THRESHOLD_GRID]
        f1, k, threshold = max(options, key=lambda o: (o[0], -o[1], o[2]))
        return {"config": configs[k], "threshold": threshold, "f1": f1}


def all_pairs(n):
    return set(combinations(range(n), 2))


def operating_r(train_curve, tuned, tuned_all):
    """Smallest fraction with F1 within F1_TOLERANCE of all pairs."""
    good = [c for c in train_curve if tuned[c["r"]]["f1"] >= tuned_all["f1"] - F1_TOLERANCE]
    return min(good, key=lambda c: c["fraction"])["r"] if good else train_curve[0]["r"]


def lsh_settings(train, method, own_shingling, seed):
    return own_shingling if method == "minhash" else tune_shingling(train, seed, method)


def shared_code_pairs(codes):
    by_code = defaultdict(list)
    for i, product_codes in enumerate(codes):
        for code in product_codes:
            by_code[code].append(i)
    return {pair for members in by_code.values() for pair in combinations(members, 2)}


def code_blocking(train_cls, test_cls, configs):
    """Blocking on shared model codes (no LSH)."""
    tuned = {n: train_cls.tune(shared_code_pairs(train_cls.codes[n]), configs)
             for n in CODE_MIN_LENGTH_GRID}
    n = max(CODE_MIN_LENGTH_GRID, key=lambda m: tuned[m]["f1"])
    candidates = shared_code_pairs(test_cls.codes[n])
    measures = scalability_measures(candidates, test_cls.duplicates, len(test_cls.products))
    f1 = test_cls.f1(test_cls.features(candidates), tuned[n]["config"], tuned[n]["threshold"])
    return {"block_code_min_length": n, **measures, "cls_f1": f1}


def run_bootstrap(products, seed, method="minhash", with_code_blocking=True, ablation=None):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = bootstrap_split(len(products), rng)
    train = [products[i] for i in train_idx]
    test = [products[i] for i in test_idx]
    train_titles = [p["clean_title"] for p in train]

    # train
    configs = [c for c in CONFIGS if not c["code_rule"]] if ablation == "nocoderule" else CONFIGS
    own = tune_shingling(train, seed)
    shingling = lsh_settings(train, method, own, seed)
    if ablation == "nofilter":
        shingling = {**shingling, "max_df": 1.0}
    train_curve = lsh_curve(train, shingling, seed)
    train_cls = Classifier(train, own)
    tuned = {c["r"]: train_cls.tune(c["candidates"], configs) for c in train_curve}
    tuned_all = train_cls.tune(all_pairs(len(train)), configs)
    chosen_r = operating_r(train_curve, tuned, tuned_all)

    # test
    test_curve = lsh_curve(test, shingling, seed, train)
    test_cls = Classifier(test, own, train_titles)
    for c in test_curve:
        t = tuned[c["r"]]
        c.update({"threshold": t["threshold"], **t["config"],
                  "cls_f1": test_cls.f1(test_cls.features(c["candidates"]), t["config"],
                                        t["threshold"])})
        del c["candidates"]   # memory
    no_lsh_f1 = test_cls.f1(test_cls.features(all_pairs(len(test))), tuned_all["config"],
                            tuned_all["threshold"])
    return {"seed": seed, "n_train": len(train), "n_test": len(test), **shingling,
            "cls_k": own["k"], "cls_within_words": own["within_words"],
            "curve": test_curve, "chosen_r": chosen_r, "no_lsh_f1": no_lsh_f1,
            "no_lsh_threshold": tuned_all["threshold"], "no_lsh_config": tuned_all["config"],
            "code_blocking": (code_blocking(train_cls, test_cls, configs)
                              if with_code_blocking else None)}


def parse_variant(args):
    flags = {"--hyperplanes": "hyperplanes", "--msmp": "msmp", "--msmp-plus": "msmp_plus"}
    minimal = "--minimal-cleaning" in args
    methods = [flags[a] for a in args if a in flags]
    ablations = [ABLATIONS[a] for a in args if a in ABLATIONS]
    unknown = [a for a in args if a not in flags and a not in ABLATIONS and a != "--minimal-cleaning"]
    if unknown or len(methods) > 1 or len(ablations) > 1 or (ablations and (methods or minimal)):
        sys.exit("Usage: [--minimal-cleaning] [--hyperplanes | --msmp | --msmp-plus] "
                 f"[--no-filter | --no-code-rule]; got {args}")
    method = methods[0] if methods else "minhash"
    variant = ("train" + ("" if method == "minhash" else "_" + method)
               + ("_mincleaning" if minimal else "") + "".join("_" + a for a in ablations) + "_final")
    return method, minimal, variant


def results_path(name, variant):
    return RESULTS_DIR / f"{name}_{variant}.csv"


def save_results(runs, variant):
    RESULTS_DIR.mkdir(exist_ok=True)
    fields = ["seed", "lsh", "k", "within_words", "max_df", "cls_k", "cls_within_words", "b",
              "r", "similarity", "code_rule",
              "code_min_length", "shop_rule", "clustering", "threshold",
              "comparisons", "fraction", "found", "pq", "pc", "f1_star", "cls_f1"]
    with open(results_path("bootstrap_results", variant), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            for c in run["curve"]:
                writer.writerow({**{k: run[k] for k in fields[:7]},
                                 **{k: c[k] for k in fields[7:]}})

    with open(results_path("no_lsh_results", variant), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "similarity", "code_rule", "code_min_length", "shop_rule",
                         "clustering", "threshold", "f1"])
        for run in runs:
            config = run["no_lsh_config"]
            writer.writerow([run["seed"], config["similarity"], config["code_rule"],
                             config["code_min_length"], config["shop_rule"], config["clustering"],
                             run["no_lsh_threshold"],
                             run["no_lsh_f1"]])

    with open(results_path("operating_point", variant), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "r", "fraction", "pc", "cls_f1", "no_lsh_f1"])
        for run in runs:
            c = next(c for c in run["curve"] if c["r"] == run["chosen_r"])
            writer.writerow([run["seed"], c["r"], c["fraction"], c["pc"], c["cls_f1"],
                             run["no_lsh_f1"]])

    if runs[0]["code_blocking"] is None:
        return
    with open(results_path("code_blocking", variant), "w", newline="") as f:
        fields = ["block_code_min_length", "comparisons", "fraction", "pq", "pc", "cls_f1"]
        writer = csv.writer(f)
        writer.writerow(["seed"] + fields)
        for run in runs:
            writer.writerow([run["seed"]] + [run["code_blocking"][k] for k in fields])


if __name__ == "__main__":
    import time

    from summary import print_summary

    method, minimal, variant = parse_variant(sys.argv[1:])
    ablation = next((ABLATIONS[a] for a in sys.argv[1:] if a in ABLATIONS), None)
    main_run = method == "minhash" and not minimal and ablation is None

    products = (minimal_clean_products if minimal else clean_products)(load_products())
    runs = []
    for seed in range(FIRST_SEED, FIRST_SEED + N_BOOTSTRAPS):
        start = time.perf_counter()
        run = run_bootstrap(products, seed, method, main_run, ablation)
        runs.append(run)
        print(f"bootstrap {seed}: train {run['n_train']}, test {run['n_test']}, "
              f"LSH {run['lsh']} (k {run['k']}, within words {run['within_words']}, "
              f"max_df {run['max_df']}), classifier shingles (k {run['cls_k']}, "
              f"within words {run['cls_within_words']}), "
              f"operating r {run['chosen_r']}, "
              f"F1 without LSH {run['no_lsh_f1']:.3f} ({time.perf_counter() - start:.0f} s)")
    save_results(runs, variant)
    print()
    print_summary(variant)
    print(f"\nResults saved in {RESULTS_DIR} (files ending in _{variant}.csv)")
