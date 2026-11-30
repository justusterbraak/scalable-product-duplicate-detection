"""Random-hyperplane LSH (cosine similarity)."""

import numpy as np

N_PLANES_DEFAULT = 600
SEED_DEFAULT = 42


def hyperplane_signatures(vectors, n_planes=N_PLANES_DEFAULT, seed=SEED_DEFAULT, chunk=300):
    rng = np.random.default_rng(seed)
    bits = np.empty((n_planes, vectors.shape[0]), dtype=np.int64)
    for start in range(0, n_planes, chunk):           # chunks (memory)
        size = min(chunk, n_planes - start)
        planes = rng.standard_normal((vectors.shape[1], size))
        bits[start:start + size] = (np.asarray(vectors @ planes) >= 0).T
    return bits


def bit_agreement(signatures, i, j):
    return float(np.mean(signatures[:, i] == signatures[:, j]))


if __name__ == "__main__":
    import random

    from classify import tfidf_vectors
    from cleaning import clean_products
    from data import load_products, true_duplicate_pairs

    products = clean_products(load_products())
    titles = [p["clean_title"] for p in products]
    vectors = tfidf_vectors(titles)
    signatures = hyperplane_signatures(vectors)
    duplicates = sorted(true_duplicate_pairs(products))

    random.seed(0)
    pairs = duplicates + [tuple(sorted(random.sample(range(len(products)), 2))) for _ in range(2000)]
    cosines = np.array([float(vectors[i].multiply(vectors[j]).sum()) for i, j in pairs])
    expected = 1 - np.arccos(np.clip(cosines, -1, 1)) / np.pi
    observed = np.array([bit_agreement(signatures, i, j) for i, j in pairs])
    print(f"Signature matrix: {signatures.shape} (hyperplanes x products)")
    print(f"Mean |bit agreement - (1 - theta/pi)|: {np.mean(np.abs(observed - expected)):.3f}")
    i, j = duplicates[0]
    print(f"Example duplicate pair: cosine {cosines[0]:.3f}, expected agreement "
          f"{expected[0]:.3f}, observed {observed[0]:.3f}")
