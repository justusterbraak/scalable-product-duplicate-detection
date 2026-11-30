"""Cleaning of titles and key-value pairs."""

import re
import unicodedata

# longest first
SHOP_NAMES = ["thenerds.net", "bestbuy.com", "newegg.com", "amazon.com", "best buy", "newegg"]

FRACTION = re.compile(r"(\d+)-(\d+)/(\d+)")
QUOTES = re.compile(r"[“”″]|''")
INCH = re.compile(r'(\d+(?:\.\d+)?)\s*-?\s*(?:"|inches|inch|in\b)')
HERTZ = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(?:hertz|hz)\b")
HYPHEN_IN_WORD = re.compile(r"(?<=[a-z0-9])-(?=[a-z0-9])")
NON_DECIMAL_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")
OTHER_CHARS = re.compile(r"[^a-z0-9. ]")


def _fraction_to_decimal(match):
    whole, num, den = (int(g) for g in match.groups())
    return f"{whole + num / den:.1f}"


def clean_text(text):
    s = text.lower()
    s = QUOTES.sub('"', s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = FRACTION.sub(_fraction_to_decimal, s)  # "46-9/10" -> "46.9"
    s = INCH.sub(r"\1inch", s)
    s = HERTZ.sub(r"\1hz", s)
    s = HYPHEN_IN_WORD.sub("", s)          # "tc-p55gt30" -> "tcp55gt30"
    s = NON_DECIMAL_DOT.sub(" ", s)        # keep "18.5", drop other dots
    s = OTHER_CHARS.sub(" ", s)
    return " ".join(s.split())


def clean_title(title):
    s = title.lower()
    for name in SHOP_NAMES:
        s = s.replace(name, " ")
    return clean_text(s)


def clean_features(features):
    return {clean_text(k): clean_text(v) for k, v in features.items()}


def clean_products(products):
    for p in products:
        p["clean_title"] = clean_title(p["title"])
        p["clean_features"] = clean_features(p["features"])
    return products


def minimal_clean_text(text):
    """Robustness check."""
    s = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]", " ", s).split())


def minimal_clean_products(products):
    for p in products:
        p["clean_title"] = minimal_clean_text(p["title"])
        p["clean_features"] = {minimal_clean_text(k): minimal_clean_text(v)
                               for k, v in p["features"].items()}
    return products


if __name__ == "__main__":
    import random

    from data import load_products

    products = clean_products(load_products())

    random.seed(1)
    for p in random.sample(products, 8):
        print(f"[{p['shop']}]")
        print("  before:", p["title"])
        print("  after: ", p["clean_title"])

    # leftovers
    leftovers = re.compile(r'"|inches|hertz|\d\s+(?:inch|hz)\b|newegg|best buy|thenerds')
    bad = [p["clean_title"] for p in products if leftovers.search(p["clean_title"])]
    print(f"\nCleaned titles with leftover variants: {len(bad)} of {len(products)}")
    for t in bad[:5]:
        print("  ", t)

    # example
    by_model = {}
    for p in products:
        by_model.setdefault(p["model_id"], []).append(p)
    group = next(g for g in by_model.values() if len({p["shop"] for p in g}) >= 3)
    print(f"\nOne model in several shops ({group[0]['model_id']}):")
    for p in group:
        print(f"  [{p['shop']}] {p['clean_title']}")
