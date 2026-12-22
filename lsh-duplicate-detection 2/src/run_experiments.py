"""Bootstrap experiment comparing LSH product representations.

    python run_experiments.py --data ../TVs-all-merged.json --bootstraps 10 --out ../results

For every bootstrap: the products drawn at least once form the training set
(about 63%), the products never drawn form the test set. The classifier is
trained on the training set; every blocking method is then evaluated on the
test set for a range of rows-per-band values r (b = 360 // r bands).
"""
import argparse
import json
import time
from dataclasses import dataclass

import numpy as np

import data
import features
import representations as rep
from evaluation import blocking_and_matching_scores, gold_pairs
from lsh import MinHasher, lsh_candidates
from matching import one_to_one, pair_scores, train_matcher

N_HASHES = 360
ROWS_PER_BAND = list(range(1, 21)) + [24, 30, 40, 60]
MINHASH_SEED = 42


def per_product(representation):
    return lambda products: [representation(p) for p in products]


@dataclass(frozen=True)
class BlockingMethod:
    name: str
    map_a: object                     # products -> list of token sets
    map_b: object = None              # optional second map (its candidates are added)
    map_b_as_fallback: bool = True    # map B may only pair products where >= 1 has no code
    use_rules: bool = True            # drop same-shop and brand-conflict candidates


HYBRID = 'Hybrid (map A + map B as fallback) + rules'
METHODS = [
    BlockingMethod('MSMP+ (baseline, no rules)', per_product(rep.msmp_plus_tokens),
                   use_rules=False),
    BlockingMethod('MSMP+ (baseline) + rules', per_product(rep.msmp_plus_tokens)),
    BlockingMethod('Title words + rules', per_product(rep.title_word_tokens)),
    # extra baseline, not reported in the paper
    BlockingMethod('Rare tokens + rules', rep.rare_tokens),
    BlockingMethod('Model-code 3-shingles (map A) + rules', per_product(rep.model_code_shingles)),
    BlockingMethod(HYBRID, per_product(rep.model_code_shingles), per_product(rep.spec_tokens)),
    # the hybrid with one part removed or changed
    BlockingMethod('Hybrid, no rules', per_product(rep.model_code_shingles),
                   per_product(rep.spec_tokens), use_rules=False),
    BlockingMethod('Hybrid, map B for all pairs (no fallback) + rules',
                   per_product(rep.model_code_shingles), per_product(rep.spec_tokens),
                   map_b_as_fallback=False),
]
NO_LSH = 'No LSH (all rule-passing pairs)'


class Blocker:
    """Candidate pairs of one blocking method on one test set. Signatures are
    computed once and reused for every r."""

    def __init__(self, method, products, hasher, rules):
        self.method = method
        self.rules = rules
        start = time.perf_counter()
        self.signatures_a = hasher.signatures(method.map_a(products))
        self.signatures_b = (hasher.signatures(method.map_b(products))
                             if method.map_b else None)
        self.signature_seconds = time.perf_counter() - start
        has_code = np.array([p['code'] is not None for p in products])
        self.both_have_code = has_code[:, None] & has_code[None, :]

    def candidates(self, rows_per_band):
        candidates = lsh_candidates(self.signatures_a, rows_per_band)
        if self.signatures_b is not None:
            candidates_b = lsh_candidates(self.signatures_b, rows_per_band)
            if self.method.map_b_as_fallback:
                candidates_b &= ~self.both_have_code
            candidates |= candidates_b
        if self.method.use_rules:
            candidates &= self.rules
        return candidates


def bootstrap_split(n_products, seed):
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_products, n_products)
    train = np.unique(drawn)
    test = np.setdiff1d(np.arange(n_products), train)
    return train, test


def evaluate_candidates(candidates, scores, gold, thresholds, shops):
    threshold, threshold_one_to_one = thresholds
    result = blocking_and_matching_scores(candidates, candidates & (scores >= threshold), gold)
    decoded = one_to_one(scores, candidates, threshold_one_to_one, shops)
    result['f1_one_to_one'] = blocking_and_matching_scores(candidates, decoded, gold)['f1']
    return result


def run_bootstrap(products, bootstrap, hasher):
    train_idx, test_idx = bootstrap_split(len(products), seed=1000 + bootstrap)
    train = [products[i] for i in train_idx]
    test = [products[i] for i in test_idx]

    model, *thresholds = train_matcher(train, seed=bootstrap)
    start = time.perf_counter()
    scores = pair_scores(test, model)
    rules = features.rule_mask(test)
    seconds_per_comparison = (time.perf_counter() - start) / rules.sum()
    gold = gold_pairs(test)
    shops = [p['shop'] for p in test]
    n_pairs = len(test) * (len(test) - 1) // 2
    print(f'bootstrap {bootstrap}: train {len(train)}, test {len(test)}, '
          f'duplicates {gold.sum()}, thresholds {thresholds[0]:.2f} / {thresholds[1]:.2f}',
          flush=True)

    def row(method, r, candidates, lsh_seconds):
        result = evaluate_candidates(candidates, scores, gold, thresholds, shops)
        result.update(bootstrap=bootstrap, method=method, r=r, b=N_HASHES // r if r else 0,
                      frac=result['comparisons'] / n_pairs, n_test=len(test),
                      lsh_seconds=lsh_seconds, seconds_per_comparison=seconds_per_comparison)
        return result

    rows = []
    for method in METHODS:
        blocker = Blocker(method, test, hasher, rules)
        for r in ROWS_PER_BAND:
            start = time.perf_counter()
            candidates = blocker.candidates(r)
            lsh_seconds = blocker.signature_seconds + time.perf_counter() - start
            rows.append(row(method.name, r, candidates, lsh_seconds))
    rows.append(row(NO_LSH, 0, rules, 0.0))  # same classifier without LSH
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='path to TVs-all-merged.json')
    parser.add_argument('--bootstraps', type=int, default=10)
    parser.add_argument('--out', default='../results')
    args = parser.parse_args()

    products = data.load_products(args.data)
    rep.add_model_codes(products)
    hasher = MinHasher(N_HASHES, seed=MINHASH_SEED)
    rows = []
    for bootstrap in range(args.bootstraps):
        start = time.time()
        rows += run_bootstrap(products, bootstrap, hasher)
        print(f'  done in {time.time() - start:.0f}s', flush=True)
    with open(f'{args.out}/results.json', 'w') as f:
        json.dump(rows, f, indent=1, default=float)


if __name__ == '__main__':
    main()
