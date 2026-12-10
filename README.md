# Scalable Product Duplicate Detection

Code for my paper for the course Text Mining and Recommender Systems (Erasmus University
Rotterdam). The goal is to find duplicate TVs across four web shops without comparing every
pair of products. LSH selects candidate pairs, and only those pairs are classified.

## Method in short

1. Cleaning: lowercase titles, unify units (inches and " become inch, hertz becomes hz),
   remove shop names and punctuation.
2. Representation: every product is the set of character k-shingles of its title. Shingles
   that occur in too many products are dropped (the frequency limit). The shingle length,
   whether shingles may cross words and the frequency limit are tuned per bootstrap (mostly
   k = 5 across words, limit 0.005).
3. Minhashing (own code): 600 hash functions h(x) = (a x + b) mod p turn each set into a
   signature. The share of equal values estimates the Jaccard similarity.
4. LSH (own code): the signatures are cut into b bands of r rows. Products that share a band
   become a candidate pair.
5. Classification: pairs from the same shop are never duplicates. If both titles contain a
   model code, the pair is a duplicate only when the codes match. Otherwise the title
   similarity (Jaccard or TF-IDF cosine) must be above a threshold.
6. Evaluation: 25 bootstraps (seeds 100-124). The filter, the classifier, the threshold and
   the number of bands are tuned on the training products. PQ, PC, F1* and F1 are computed
   on the test products.

The model ID is only used to check the results, never to find duplicates.

## Files

- data.py: load the data and the true duplicate pairs
- cleaning.py: clean the titles
- representation.py: shingle sets and the frequency filter
- minhash.py: minhash signatures
- lsh.py: LSH and PQ, PC, F1*
- classify.py: classifier and F1
- model_words.py: model words of MSMP and MSMP+
- hyperplanes.py: random hyperplanes (comparison)
- evaluate.py: bootstrap evaluation
- summary.py: print the averaged results
- plots.py: figure of the paper
- compare.py: table and t-tests
- scaling.py: scaling check

The results folder has the results and the figure of the paper.

## Usage

Python 3.10 or newer.

```bash
pip install -r requirements.txt   # data: see Data below

python src/evaluate.py   # our method, about 30 min
python src/summary.py    # print the results
python src/plots.py      # figure
python src/compare.py    # table and t-tests

python src/evaluate.py --no-filter      # without the filter
python src/evaluate.py --no-code-rule   # without the model code rule
python src/scaling.py                   # scaling check
```

evaluate.py also takes --msmp, --msmp-plus, --hyperplanes and --minimal-cleaning for the
comparisons in the paper. summary.py takes the same options. All seeds are fixed, so every run
gives the same numbers. One bootstrap takes about 70 seconds on my laptop.

## Data

The data is not in this repository. Download
https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip and unzip it to
data/TVs-all-merged.json.
