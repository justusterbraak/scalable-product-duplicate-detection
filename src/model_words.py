"""MSMP and MSMP+ model words (baselines)."""


def is_model_word(word):
    has_digit = any(c.isdigit() for c in word)
    has_other = any(not c.isdigit() for c in word)
    return has_digit and has_other


def has_number(word):
    return any(c.isdigit() for c in word)


def msmp_set(product):
    return {w for w in product["clean_title"].split() if is_model_word(w)}


def msmp_plus_set(product):
    """Title and key-value values."""
    title_words = {w for w in product["clean_title"].split() if has_number(w)}
    value_words = {w for value in product["clean_features"].values()
                   for w in value.split() if has_number(w)}
    return title_words | value_words


REPRESENTATIONS = {"msmp": msmp_set, "msmp_plus": msmp_plus_set}


if __name__ == "__main__":
    from cleaning import clean_products
    from data import load_products

    products = clean_products(load_products())
    example = next(p for p in products if p["clean_title"].startswith("samsung un46es6580"))
    print("Title:", example["clean_title"])
    print("MSMP: ", sorted(msmp_set(example)))
    print("MSMP+:", sorted(msmp_plus_set(example))[:20], "...")
    for name, make in REPRESENTATIONS.items():
        sets = [make(p) for p in products]
        print(f"{name}: average set size {sum(map(len, sets)) / len(sets):.1f}, "
              f"empty sets {sum(not s for s in sets)}")
