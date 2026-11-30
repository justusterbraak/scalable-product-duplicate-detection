"""Minhashing."""

import numpy as np

PRIME = 2_147_483_647   # 2^31 - 1
N_HASHES_DEFAULT = 600
SEED_DEFAULT = 42


def build_vocabulary(sets):
    shingles = sorted(set().union(*sets))
    return {s: i for i, s in enumerate(shingles)}


def minhash_signatures(sets, n_hashes=N_HASHES_DEFAULT, seed=SEED_DEFAULT):
    """h(x) = (a*x + b) mod PRIME, empty sets get PRIME."""
    vocab = build_vocabulary(sets)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=n_hashes, dtype=np.int64)
    b = rng.integers(0, PRIME, size=n_hashes, dtype=np.int64)

    signatures = np.full((n_hashes, len(sets)), PRIME, dtype=np.int64)
    for col, shingle_set in enumerate(sets):
        if not shingle_set:
            continue
        ids = np.fromiter((vocab[s] for s in shingle_set), dtype=np.int64)
        hashes = (a[:, None] * ids[None, :] + b[:, None]) % PRIME   # n_hashes x |set|
        signatures[:, col] = hashes.min(axis=1)
    return signatures


def signature_similarity(signatures, i, j):
    return float(np.mean(signatures[:, i] == signatures[:, j]))


if __name__ == "__main__":
    import random
    import time

    from cleaning import clean_products
    from data import load_products, true_duplicate_pairs
    from representation import build_shingle_sets, jaccard

    products = clean_products(load_products())
    sets = build_shingle_sets([p["clean_title"] for p in products])
    duplicates = sorted(true_duplicate_pairs(products))

    random.seed(0)
    n = len(products)
    others = set()
    while len(others) < 2000:
        pair = tuple(sorted(random.sample(range(n), 2)))
        if pair not in duplicates:
            others.add(pair)
    pairs = duplicates + sorted(others)
    exact = np.array([jaccard(sets[i], sets[j]) for i, j in pairs])

    # reproducible
    same = np.array_equal(minhash_signatures(sets, 50), minhash_signatures(sets, 50))
    print(f"Reproducible with fixed seed: {same}\n")

    is_dup = np.arange(len(pairs)) < len(duplicates)
    print("Mean |estimate - exact Jaccard|")
    print("n_hashes   time (s)   duplicate pairs   random pairs   theory sd at J=0.45")
    for n_hashes in [50, 100, 300, 600, 1200]:
        start = time.perf_counter()
        sig = minhash_signatures(sets, n_hashes)
        seconds = time.perf_counter() - start
        estimate = np.array([signature_similarity(sig, i, j) for i, j in pairs])
        error = np.abs(estimate - exact)
        theory = np.sqrt(0.45 * 0.55 / n_hashes)
        print(f"{n_hashes:8d}   {seconds:8.2f}   {error[is_dup].mean():15.3f}   "
              f"{error[~is_dup].mean():12.3f}   {theory:19.3f}")

    sig = minhash_signatures(sets)
    i, j = duplicates[0]
    print(f"\nExample duplicate pair ({products[i]['model_id']}):")
    print(f"  exact Jaccard:        {jaccard(sets[i], sets[j]):.3f}")
    print(f"  signature similarity: {signature_similarity(sig, i, j):.3f}  (n_hashes = {N_HASHES_DEFAULT})")
    print(f"  first 5 signature values product i: {sig[:5, i].tolist()}")
    print(f"  first 5 signature values product j: {sig[:5, j].tolist()}")
    print(f"\nSignature matrix shape: {sig.shape}  (hash functions x products)")
