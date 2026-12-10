# Scalable Product Duplicate Detection

Code for my paper for the course Text Mining and Recommender Systems (Erasmus University
Rotterdam). The goal is to find duplicate TVs across four web shops without comparing every
pair of products. LSH selects candidate pairs, and only those pairs are classified.

## Method

1. Clean the titles: lowercase, write units the same way (inch, hz), remove shop names and
   punctuation.
2. Turn each title into a set of character shingles. Shingles that occur in too many products
   are removed.
3. Minhash each set with 600 hash functions (own code).
4. Split the signatures into b bands of r rows. Products that share a band become a candidate
   pair (own code).
5. Classify the candidate pairs with a shop rule, a model code rule and a similarity threshold.
6. Evaluate with 25 bootstraps. The parameters are tuned on the training products and the
   results are computed on the test products.

The modelID is only used to check the results, not to find duplicates.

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
