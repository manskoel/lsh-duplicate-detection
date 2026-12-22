# Model-Code-Based LSH for Scalable Product Duplicate Detection

This is the code for the paper of the same name. It finds duplicate product offers (the same TV
sold by different web shops) in a data set of 1,624 TV offers from Amazon, Newegg, Best Buy and
TheNerds. Comparing every pair of offers does not scale, so candidate pairs are first selected
with Locality-Sensitive Hashing (LSH) MinHash and banding are implemented from scratch.

## Method

The new part is the product representation used for LSH. Each product is mapped to two token sets:

* **Map A, model-code shingles.** The model code is taken from the title
  (`Samsung UN46ES6580 46" 1080p ...` → `un46es6580`) and split into character 3-shingles.
  Offers of the same TV share most 3-shingles of their code, even when shops write the code
  differently (`TC-P42X3` and `TCP42X3`, `UN46ES6580` and `UN46ES6580FXZA`).
* **Map B, specification signature.** Brand, screen size, resolution, refresh rate and panel
  type, plus combinations of these. Map B is a **fallback**: it only proposes a pair if at least
  one of the two offers has no model code in its title. Pairs in which both offers have a code
  are judged by map A alone.

The pipeline has four steps:

1. Clean each product and build maps A and B.
2. Select candidate pairs with MinHash and LSH.
3. Drop candidates from the same shop or with different detected brands.
4. Classify the remaining candidates with gradient-boosted trees, and keep a pair only if the two
   offers are each other's best match in their shops (one-to-one decoding).

The modelID is used only as the gold standard: to train the classifier on the training part of
each bootstrap and to evaluate on the test part. No representation, rule or feature reads it.

## Results

Means over 10 bootstraps:

| | Fraction of comparisons for PC ≥ 0.95 | F1 at that point |
|---|---|---|
| Hybrid (map A + map B as fallback) | 0.16% | 0.801 |
| MSMP+ representation, with the two rules | 5.72% | 0.799 |
| MSMP+ representation, without the rules | 68.8% | 0.799 |
| No LSH: the same classifier on all pairs that pass the two rules | 8.78% | 0.799 |

![PC, PQ, F1* and F1 against the fraction of comparisons](figures/main_comparison.png)

All methods and settings are in [`results/summary_table.md`](results/summary_table.md), and the
hybrid for every r is in [`results/hybrid_by_r.md`](results/hybrid_by_r.md). The "Rare tokens"
row is an extra baseline that is not reported in the paper.

## Structure

```
src/
  data.py             load the JSON, normalise units, detect brand and specifications
  representations.py  token sets for LSH: map A, map B and the baselines
  lsh.py              own MinHash signatures and banding LSH
  features.py         the two pair rules (same shop, different brand) and 21 pair features
  matching.py         pair classifier, threshold choice, one-to-one decoding
  evaluation.py       PQ, PC, F1*, F1
  run_experiments.py  bootstrap experiment over all methods and band settings
  make_figures.py     figure and summary tables from results/results.json
results/              results.json (every bootstrap, method and r) and summary tables
figures/              main_comparison.pdf/.png
requirements.txt      Python packages
```

## Usage

You need Python 3.10 or newer.

1. Download the data from
   <https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip>, unzip it and put
   `TVs-all-merged.json` in the main folder of this repository. The data is not included here.
2. Install the packages and run the experiment from the main folder:

```
pip install -r requirements.txt
cd src
python run_experiments.py --data ../TVs-all-merged.json --bootstraps 10 --out ../results
python make_figures.py --results ../results --figures ../figures
```

The full run took about 3 minutes; other computers may be faster or
slower. All random seeds are fixed, so a run can be repeated. The commands overwrite the files in
`results/` and `figures/`.

## Settings

| Setting | Value |
|---|---|
| MinHash functions | n = 360, h(x) = (a·x + b) mod (2^31 − 1) |
| Rows per band r | 1–20, 24, 30, 40, 60 (b = ⌊360 / r⌋ bands) |
| Shingle size | 3 characters, with start and end markers |
| Classifier | scikit-learn `HistGradientBoostingClassifier` (300 iterations, learning rate 0.08, 15 leaves) |
| Threshold | chosen on 5-fold out-of-fold predictions of the training set |
| Bootstraps | 10 (training set = offers drawn at least once, test set = the rest) |
