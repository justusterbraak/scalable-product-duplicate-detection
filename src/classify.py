"""Classification of candidate pairs."""

import re
from itertools import combinations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from representation import K_DEFAULT, title_shingles

# measurements (46inch, 120hz)
UNIT = re.compile(r"^\d+(?:\.\d+)?[a-z]{1,4}$")

# classifier configurations
CONFIGS = [{"similarity": similarity, "code_rule": code_rule, "shop_rule": shop_rule,
            "clustering": clustering}
           for clustering in (False, True)
           for similarity in ("tfidf", "jaccard")
           for code_rule in (True, False)
           for shop_rule in (True, False)]
DEFAULT_CONFIG = {"similarity": "tfidf", "code_rule": True, "shop_rule": True, "clustering": False}


CODE_MIN_LENGTH_DEFAULT = 5


def _shingle_counts(titles, reference_titles=None, k=K_DEFAULT, within_words=True):
    vectorizer = CountVectorizer(analyzer=lambda title: list(title_shingles(title, k, within_words)))
    vectorizer.fit(list(titles) + list(reference_titles or []))
    counts = vectorizer.transform(titles)
    reference = counts if reference_titles is None else vectorizer.transform(reference_titles)
    return counts, reference


def tfidf_vectors(titles, reference_titles=None, k=K_DEFAULT, within_words=True):
    counts, reference = _shingle_counts(titles, reference_titles, k, within_words)
    doc_freq = np.asarray((reference > 0).sum(axis=0)).ravel()
    idf = np.log((1 + reference.shape[0]) / (1 + doc_freq)) + 1
    return normalize(counts.multiply(idf).tocsr())


def shingle_matrix(titles, k=K_DEFAULT, within_words=True):
    counts, _ = _shingle_counts(titles, None, k, within_words)
    return (counts > 0).astype(np.float64).tocsr()


def model_codes(titles, min_length=CODE_MIN_LENGTH_DEFAULT):
    return [
        {w for w in title.split()
         if len(w) >= min_length and re.search(r"\d", w) and re.search(r"[a-z]", w) and not UNIT.match(w)}
        for title in titles
    ]


def _row_dots(matrix, first, second, chunk=100_000):
    return np.concatenate([
        np.asarray(matrix[first[s:s + chunk]].multiply(matrix[second[s:s + chunk]])
                   .sum(axis=1)).ravel()
        for s in range(0, len(first), chunk)
    ])


def pair_features(products, pairs, vectors, binary, codes):
    pairs = sorted(pairs)
    if not pairs:
        empty = np.zeros(0)
        return {"pairs": [], "tfidf": empty, "jaccard": empty,
                "same_shop": empty.astype(bool), "both_codes": empty.astype(bool),
                "codes_match": empty.astype(bool)}
    first, second = (np.array(side) for side in zip(*pairs))
    intersection = _row_dots(binary, first, second)
    sizes = np.asarray(binary.sum(axis=1)).ravel()
    union = sizes[first] + sizes[second] - intersection
    return {
        "pairs": pairs,
        "tfidf": _row_dots(vectors, first, second),
        "jaccard": np.divide(intersection, union, out=np.zeros_like(union), where=union > 0),
        "same_shop": np.array([products[i]["shop"] == products[j]["shop"] for i, j in pairs]),
        **code_features(pairs, codes),
    }


def code_features(pairs, codes):
    return {"both_codes": np.array([bool(codes[i] and codes[j]) for i, j in pairs], dtype=bool),
            "codes_match": np.array([bool(codes[i] & codes[j]) for i, j in pairs], dtype=bool)}


def predict(features, config, threshold):
    """Shop rule, code rule and similarity threshold."""
    predicted = features[config["similarity"]] >= threshold
    if config["code_rule"]:
        predicted = np.where(features["both_codes"], features["codes_match"], predicted)
    if config["shop_rule"]:
        predicted = predicted & ~features["same_shop"]
    return predicted


def cluster_pairs(pairs, scores, shops=None, codes=None):
    """Single linkage with shop and code constraints."""
    cluster_of = {}

    def cluster(x):
        if x not in cluster_of:
            cluster_of[x] = {"members": {x},
                             "shops": {shops[x]} if shops is not None else set(),
                             "codes": set(codes[x]) if codes is not None else set()}
        return cluster_of[x]

    for _, (i, j) in sorted(zip(scores, pairs), key=lambda item: -item[0]):
        a, b = cluster(i), cluster(j)
        if a is b or a["shops"] & b["shops"]:
            continue
        if a["codes"] and b["codes"] and not a["codes"] & b["codes"]:
            continue
        a["members"] |= b["members"]
        a["shops"] |= b["shops"]
        a["codes"] |= b["codes"]
        for x in b["members"]:
            cluster_of[x] = a

    clusters = {id(c): c["members"] for c in cluster_of.values()}
    return {pair for members in clusters.values() for pair in combinations(sorted(members), 2)}


def predict_pairs(features, config, threshold, shops, codes):
    mask = predict(features, config, threshold)
    pairs = [pair for pair, keep in zip(features["pairs"], mask) if keep]
    if not config["clustering"]:
        return set(pairs)
    scores = features[config["similarity"]][mask]
    if config["code_rule"]:   # shared code first
        scores = np.where(features["both_codes"][mask] & features["codes_match"][mask], 2.0, scores)
    return cluster_pairs(pairs, scores, shops if config["shop_rule"] else None,
                         codes if config["code_rule"] else None)


def classify_pairs(products, candidates, vectors, codes, threshold, config=DEFAULT_CONFIG,
                   binary=None):
    if binary is None:
        binary = shingle_matrix([p["clean_title"] for p in products])
    features = pair_features(products, candidates, vectors, binary, codes)
    return predict_pairs(features, config, threshold, [p["shop"] for p in products], codes)


def f1_measure(predicted, duplicates):
    tp = len(predicted & duplicates)
    fp = len(predicted) - tp
    fn = len(duplicates) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    from cleaning import clean_products
    from data import load_products, true_duplicate_pairs
    from lsh import lsh_candidate_pairs, scalability_measures
    from minhash import minhash_signatures
    from representation import build_shingle_sets

    products = clean_products(load_products())
    titles = [p["clean_title"] for p in products]
    signatures = minhash_signatures(build_shingle_sets(titles))
    duplicates = true_duplicate_pairs(products)
    vectors = tfidf_vectors(titles)
    codes = model_codes(titles)

    b, r = 200, 3
    candidates = lsh_candidate_pairs(signatures, b, r)
    lsh = scalability_measures(candidates, duplicates, len(products))
    same_shop_dups = sum(products[i]["shop"] == products[j]["shop"] for i, j in duplicates)
    print(f"LSH b = {b}, r = {r}: {lsh['comparisons']} candidates, PC = {lsh['pc']:.3f}")
    print(f"True duplicate pairs from the same shop (never found): {same_shop_dups}")
    print(f"Titles with a model code: {sum(bool(c) for c in codes)} of {len(titles)}\n")

    print("Full dataset, exploration only (threshold will be chosen on training data)")
    print("threshold   predicted    TP    FP    FN   precision   recall     F1")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]:
        m = f1_measure(classify_pairs(products, candidates, vectors, codes, threshold), duplicates)
        print(f"{threshold:9.2f}   {m['tp'] + m['fp']:9d}   {m['tp']:3d}   {m['fp']:3d}   "
              f"{m['fn']:3d}   {m['precision']:9.3f}   {m['recall']:6.3f}   {m['f1']:.3f}")
