"""LSH banding and scalability measures."""

import numpy as np

from minhash import PRIME

DEDUP_EVERY = 5_000_000   # deduplication


def lsh_candidate_pairs(signatures, b, r):
    """Candidate pairs (i, j) with b bands of r rows."""
    n_hashes, n_products = signatures.shape
    if b * r > n_hashes:
        raise ValueError(f"b * r = {b * r} is larger than the signature length {n_hashes}")

    products = np.flatnonzero(signatures[0] != PRIME)   # skip empty sets
    codes = [np.zeros(0, dtype=np.int64)]   # i * n + j
    pending = 0
    for band in range(b):
        block = signatures[band * r:(band + 1) * r, products].T          # products x r
        # buckets
        order = np.lexsort(block.T[::-1])
        rows = block[order]
        new_bucket = np.ones(len(rows), dtype=bool)
        new_bucket[1:] = np.any(rows[1:] != rows[:-1], axis=1)
        starts = np.flatnonzero(new_bucket)
        sizes = np.diff(np.append(starts, len(rows)))
        members = products[order]
        band_start = len(codes)

        # buckets of 2
        pair_starts = starts[sizes == 2]
        a, b2 = members[pair_starts], members[pair_starts + 1]
        codes.append(np.minimum(a, b2) * n_products + np.maximum(a, b2))
        # larger buckets
        for start, size in zip(starts[sizes > 2], sizes[sizes > 2]):
            m = np.sort(members[start:start + size])
            first, second = np.triu_indices(size, k=1)
            codes.append(m[first] * n_products + m[second])
        # remove duplicates
        pending += sum(len(c) for c in codes[band_start:])
        if pending > DEDUP_EVERY:
            codes, pending = [np.unique(np.concatenate(codes))], 0

    found = np.unique(np.concatenate(codes))
    return set(zip((found // n_products).tolist(), (found % n_products).tolist()))


def scalability_measures(candidates, duplicates, n_products):
    comparisons = len(candidates)
    found = len(candidates & duplicates)
    possible = n_products * (n_products - 1) // 2

    pq = found / comparisons if comparisons else 0.0
    pc = found / len(duplicates) if duplicates else 0.0
    f1_star = 2 * pq * pc / (pq + pc) if pq + pc else 0.0
    return {
        "comparisons": comparisons,
        "fraction": comparisons / possible,
        "found": found,
        "pq": pq,
        "pc": pc,
        "f1_star": f1_star,
    }


def band_settings(n_hashes):
    return [(n_hashes // r, r) for r in range(1, n_hashes + 1) if n_hashes % r == 0]


def threshold(b, r):
    """(1/b)^(1/r)"""
    return (1 / b) ** (1 / r)


if __name__ == "__main__":
    from cleaning import clean_products
    from data import load_products, true_duplicate_pairs
    from minhash import minhash_signatures
    from representation import build_shingle_sets, jaccard

    products = clean_products(load_products())
    sets = build_shingle_sets([p["clean_title"] for p in products])
    signatures = minhash_signatures(sets)
    duplicates = true_duplicate_pairs(products)
    n = len(products)

    print("Full dataset (no bootstrap yet), n_hashes = 600")
    print("    r     b   threshold   comparisons   fraction   found     PQ      PC     F1*")
    for b, r in band_settings(signatures.shape[0]):
        if r > 60:
            break
        m = scalability_measures(lsh_candidate_pairs(signatures, b, r), duplicates, n)
        print(f"{r:5d} {b:5d}   {threshold(b, r):9.2f}   {m['comparisons']:11d}   "
              f"{m['fraction']:8.4f}   {m['found']:5d}   {m['pq']:.4f}  {m['pc']:.3f}  "
              f"{m['f1_star']:.4f}")

    # S-curve check
    b, r = 120, 5
    candidates = lsh_candidate_pairs(signatures, b, r)
    print(f"\nS-curve check for b = {b}, r = {r} (duplicate pairs only)")
    print("  Jaccard bin    pairs   share candidate   theory (mean over pairs)")
    edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.01]
    similarity = {pair: jaccard(sets[pair[0]], sets[pair[1]]) for pair in duplicates}
    for low, high in zip(edges, edges[1:]):
        in_bin = [pair for pair, s in similarity.items() if low <= s < high]
        if not in_bin:
            continue
        share = sum(pair in candidates for pair in in_bin) / len(in_bin)
        theory = np.mean([1 - (1 - similarity[pair] ** r) ** b for pair in in_bin])
        print(f"  [{low:.1f}, {min(high, 1.0):.1f})   {len(in_bin):5d}   {share:15.2f}   "
              f"{theory:24.2f}")
