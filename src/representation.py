"""Shingle sets."""

from collections import Counter

K_DEFAULT = 4          # shingle length
MAX_DF_DEFAULT = 0.2   # frequency limit


def word_shingles(title, k=K_DEFAULT):
    shingles = set()
    for word in title.split():
        if len(word) <= k:
            shingles.add(word)
        else:
            shingles.update(word[i:i + k] for i in range(len(word) - k + 1))
    return shingles


def title_shingles(title, k=K_DEFAULT, within_words=True):
    if within_words:
        return word_shingles(title, k)
    if len(title) <= k:
        return {title}
    return {title[i:i + k] for i in range(len(title) - k + 1)}


def build_shingle_sets(titles, k=K_DEFAULT, max_df=MAX_DF_DEFAULT, reference_titles=None,
                       within_words=True):
    sets = [title_shingles(t, k, within_words) for t in titles]
    reference_sets = (None if reference_titles is None
                      else [title_shingles(t, k, within_words) for t in reference_titles])
    return filter_common(sets, max_df, reference_sets)


def filter_common(sets, max_df, reference_sets=None):
    """Frequency filter."""
    if reference_sets is None:
        reference_sets = sets
    doc_freq = Counter(e for s in reference_sets for e in s)
    limit = max_df * len(reference_sets)
    return [{e for e in s if doc_freq[e] <= limit} for s in sets]


def jaccard(a, b):
    union = len(a | b)
    return len(a & b) / union if union else 0.0


if __name__ == "__main__":
    import random

    from cleaning import clean_products
    from data import load_products, true_duplicate_pairs

    products = clean_products(load_products())
    titles = [p["clean_title"] for p in products]
    sets = build_shingle_sets(titles)
    duplicates = true_duplicate_pairs(products)

    # example
    i, j = sorted(duplicates)[0]
    full_i, full_j = word_shingles(titles[i]), word_shingles(titles[j])
    print("Example duplicate pair:")
    print(f"  [{products[i]['shop']}] {titles[i]}")
    print(f"  [{products[j]['shop']}] {titles[j]}")
    print(f"  Jaccard without filter: {jaccard(full_i, full_j):.2f}")
    print(f"  Jaccard with filter:    {jaccard(sets[i], sets[j]):.2f}")
    print(f"  Shared shingles kept:   {sorted(sets[i] & sets[j])}")

    # removed shingles
    doc_freq = Counter(s for t in titles for s in word_shingles(t))
    removed = [(s, c) for s, c in doc_freq.most_common() if c > MAX_DF_DEFAULT * len(titles)]
    print(f"\nRemoved shingles ({len(removed)}):", ", ".join(f"{s} ({c})" for s, c in removed))

    # duplicates vs non-duplicates
    random.seed(0)
    n = len(products)
    non_duplicates = set()
    while len(non_duplicates) < 20000:
        pair = tuple(sorted(random.sample(range(n), 2)))
        if pair not in duplicates:
            non_duplicates.add(pair)
    dup_sim = sorted(jaccard(sets[a], sets[b]) for a, b in duplicates)
    non_sim = sorted(jaccard(sets[a], sets[b]) for a, b in non_duplicates)
    print("\nJaccard similarity           mean   10% quantile   99% quantile")
    print(f"  true duplicates ({len(dup_sim)})      {sum(dup_sim) / len(dup_sim):.3f}  "
          f"{dup_sim[len(dup_sim) // 10]:.3f}")
    print(f"  random non-duplicates      {sum(non_sim) / len(non_sim):.3f}                 "
          f"{non_sim[int(0.99 * len(non_sim))]:.3f}")
    print(f"\nProducts with an empty set:  {sum(not s for s in sets)}")
    print(f"Average set size:            {sum(len(s) for s in sets) / n:.1f} shingles")
