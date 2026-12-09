# Scalable Product Duplicate Detection

Web shops describe the same product in different ways, so aggregating product data from
several shops requires duplicate detection: deciding which product descriptions refer to the
same product. Comparing every pair of products does not scale. This project uses a
self-implemented Locality Sensitive Hashing (LSH) step to select a small set of candidate
pairs, and only classifies those pairs. The approach is evaluated on 1,624 TV descriptions
from four Web shops, for both efficacy (F1) and efficiency (number of comparisons).

This code belongs to a paper for the course Text Mining and Recommender Systems
(Erasmus University Rotterdam).

## Method in short

1. Cleaning: lowercase titles, unify units (`"`, `-inch`, `inches` -> `inch`,
   `Hertz` -> `hz`), remove shop names and punctuation.
2. Representation: every product is the set of character k-shingles of its title.
   Shingles that occur in too many products are dropped (the frequency limit). The shingle
   length, whether shingles may cross words and the frequency limit are tuned per bootstrap
   (mostly k = 5 across words, limit 0.005).
3. Minhashing (own implementation): 600 hash functions `(a*x + b) mod p` turn each set
   into a signature whose agreement estimates the Jaccard similarity.
4. LSH (own implementation): the signatures are cut into `b` bands of `r` rows. Products
   that share a band become a candidate pair.
5. Classification of candidate pairs: pairs from the same shop are never duplicates. If
   both titles contain a model code, the pair is a duplicate exactly when the codes match.
   Otherwise the title similarity (Jaccard or TF-IDF cosine) must exceed a threshold.
6. Evaluation: 25 bootstraps (seeds 100-124). On the bootstrap sample (about 63% of the
   products) the code
   tunes the filter limit, the classifier design (TF-IDF or Jaccard similarity, code rule
   on/off, shop rule on/off, pairwise or clustered), the similarity threshold and an
   operating point (the LSH setting with the fewest comparisons whose training F1 is within
   0.01 of comparing all pairs). All
   measures are computed on the out-of-sample products: pair quality, pair completeness, F1*
   and F1, for every `(b, r)`. As a reference without LSH, every run also reports blocking
   on a shared model code from the title (only pairs that share a code are compared).

The model ID of a product is only used as the gold standard for tuning and evaluation, never
to find duplicates.

## Repository structure

```
data/
  TVs-all-merged.json   the dataset (download it first, see Data)
src/
  data.py               load the products and build the gold-standard duplicate pairs
  cleaning.py           normalise titles and feature values
  representation.py     shingle sets and Jaccard similarity
  minhash.py            minhash signatures (own implementation)
  hyperplanes.py        random-hyperplane signatures for cosine LSH (own implementation)
  model_words.py        MSMP and MSMP+ model-word representations (baselines)
  lsh.py                LSH banding and the scalability measures PQ, PC, F1*
  classify.py           duplicate classification and the F1-measure
  evaluate.py           bootstrap evaluation, writes results/*.csv
  summary.py            table of the averaged results, incl. comparison with all pairs
  plots.py              figure of PQ, PC, F1* and F1 against the fraction of comparisons
  compare.py            table and paired t-tests (Bonferroni) comparing the LSH methods
  scaling.py            candidate pairs on random subsets: fixed vs fractional frequency limit
results/                the results of the paper (csv), and the figure of the paper (pdf)
```

## Usage

Requires Python 3.10 or newer (tested with Python 3.14, numpy 2.4, scikit-learn 1.8,
matplotlib 3.10).

```bash
pip install -r requirements.txt   # and download the data, see Data below

python src/evaluate.py   # bootstrap evaluation of our method, about 30 minutes
python src/summary.py    # print the averaged results again from results/*.csv
python src/plots.py      # figure of the paper: our shingles, MSMP and MSMP+ (after running them)
python src/compare.py    # table and paired t-tests (after running every variant)

python src/evaluate.py --no-filter      # ablation: LSH without the frequency filter
python src/evaluate.py --no-code-rule   # ablation: classifier without the model code rule
python src/scaling.py                  # scaling check of the frequency limit
```

The shingle filter and the IDF weights of the test products are counted on the training
products only. Adding `--hyperplanes` replaces minhash by random-hyperplane LSH on TF-IDF vectors (a
comparison with another LSH family). Adding `--msmp` or `--msmp-plus` runs a baseline in which
LSH uses the model words of previous work (MSMP, MSMP+) instead of our shingles. Their
frequency filter is tuned on the training products in the same way as ours (no filter is one
of the options). In all these
comparisons the classifier is exactly the one of our own method, so only the LSH step differs.
Adding `--minimal-cleaning` is a robustness check that replaces all cleaning rules by
lowercasing and removing punctuation. For example, `python src/evaluate.py --msmp` runs the
MSMP baseline. The same arguments work for `summary.py`. Results of each variant are saved in separate
files, for example `results/*_train_final.csv` and `results/*_train_msmp_final.csv`.

Two ablations show what the main parts of our method add. `--no-filter` switches off the
frequency filter in the LSH step only. The shingle length and variant are tuned as usual, and
the classifier is unchanged. `--no-code-rule` removes the model code rule from the classifier
options, so only the similarity, the shop rule and the clustering remain. An ablation cannot
be combined with another option. Without the filter almost every pair becomes a candidate,
so this run is slower (about 100 to 500 seconds per bootstrap) and needs more memory. The
results are saved in `results/*_train_nofilter_final.csv` and
`results/*_train_nocoderule_final.csv`.

Every module in `src/` can also be run on its own to check that step on the full dataset,
for example `python src/lsh.py` prints the candidate pairs and PQ/PC/F1* for every `(b, r)`.

All random choices use fixed seeds, so every run gives the same numbers. The minhash hash
functions and the hyperplanes are drawn with the bootstrap seed, so their randomness is part
of the spread over the bootstraps. One bootstrap of our method takes about 71 seconds on a
laptop with an Intel Core i7-13620H processor and 16 GB of memory (the other variants 71-101
seconds).

## Data

The dataset is not included in this repository. Download
https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip and unzip it so that the file
is at `data/TVs-all-merged.json`. It contains 1,624 TV descriptions from Amazon.com,
Newegg.com, BestBuy.com and TheNerds.net.
