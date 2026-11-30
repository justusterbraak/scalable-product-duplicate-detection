"""Data and gold standard."""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"
DATA_URL = "https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip"


def load_products(path=DATA_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Download {DATA_URL} and unzip it into the "
                                f"data/ folder (see README).")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    products = []
    for model_id, descriptions in raw.items():
        for d in descriptions:
            products.append({
                "shop": d["shop"],
                "title": d["title"],
                "features": d["featuresMap"],
                "model_id": model_id,
            })
    return products


def true_duplicate_pairs(products, indices=None):
    if indices is None:
        indices = range(len(products))

    by_model = defaultdict(list)
    for i in indices:
        by_model[products[i]["model_id"]].append(i)

    pairs = set()
    for members in by_model.values():
        pairs.update(combinations(sorted(members), 2))
    return pairs


if __name__ == "__main__":
    products = load_products()
    n = len(products)
    n_models = len({p["model_id"] for p in products})
    duplicates = true_duplicate_pairs(products)

    print(f"Products:               {n}")
    print(f"Unique models:          {n_models}")
    print(f"Possible pairs:         {n * (n - 1) // 2}")
    print(f"True duplicate pairs:   {len(duplicates)}")

    shops = defaultdict(int)
    for p in products:
        shops[p["shop"]] += 1
    print("Products per shop:     ", dict(shops))
