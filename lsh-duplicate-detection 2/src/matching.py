"""Duplicate decision for candidate pairs: a pair classifier plus
shop-aware one-to-one decoding.

The classifier is trained on the training split only (its labels come from
the modelID there), and its decision threshold is chosen on out-of-fold
predictions within that split, so it never sees the test data.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

import features
from evaluation import f1_score, gold_pairs

CLASSIFIER_PARAMS = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=15,
                         l2_regularization=1.0)
N_FOLDS = 5
THRESHOLD_GRID = np.linspace(0.05, 0.95, 46)


def pair_scores(products, model):
    """Duplicate probability of every pair that passes the rules.

    For the experiment we score all rule-passing pairs once and then look up
    the scores of the LSH candidates for every LSH setting. This gives the same
    result as scoring only the candidates, because each pair is scored on its own.
    """
    allowed = features.rule_mask(products)
    pairs_i, pairs_j = np.nonzero(allowed)
    X = features.feature_matrix(features.prepare(products), pairs_i, pairs_j)
    scores = np.zeros((len(products), len(products)))
    scores[pairs_i, pairs_j] = model.predict_proba(X)[:, 1]
    return scores


def train_matcher(products, seed):
    """Fit the classifier on all rule-passing pairs of the training products.

    Returns the model and two thresholds: one for plain thresholding and one
    for thresholding followed by one-to-one decoding.
    """
    allowed = features.rule_mask(products)
    gold = gold_pairs(products)
    pairs_i, pairs_j = np.nonzero(allowed)
    X = features.feature_matrix(features.prepare(products), pairs_i, pairs_j)
    y = gold[pairs_i, pairs_j].astype(int)
    params = dict(CLASSIFIER_PARAMS, random_state=seed)

    out_of_fold = np.zeros(len(y))
    for fit_idx, held_out_idx in StratifiedKFold(N_FOLDS, shuffle=True,
                                                 random_state=seed).split(X, y):
        fold_model = HistGradientBoostingClassifier(**params).fit(X[fit_idx], y[fit_idx])
        out_of_fold[held_out_idx] = fold_model.predict_proba(X[held_out_idx])[:, 1]
    scores = np.zeros((len(products), len(products)))
    scores[pairs_i, pairs_j] = out_of_fold

    shops = [p['shop'] for p in products]
    threshold = max(THRESHOLD_GRID,
                    key=lambda t: f1_score(allowed & (scores >= t), gold))
    threshold_one_to_one = max(THRESHOLD_GRID,
                               key=lambda t: f1_score(one_to_one(scores, allowed, t, shops), gold))
    model = HistGradientBoostingClassifier(**params).fit(X, y)
    return model, threshold, threshold_one_to_one


def one_to_one(scores, candidates, threshold, shops):
    """Shop-aware one-to-one decoding.

    A web shop lists a TV at most once, so a product has at most one duplicate
    in every other shop. A candidate pair (i, j) with a score above the
    threshold is kept only if j is i's best-scoring candidate in j's shop AND
    i is j's best-scoring candidate in i's shop (a mutual best match).
    """
    shops = np.asarray(shops)
    symmetric = np.where(candidates, scores, 0.0)
    symmetric = symmetric + symmetric.T
    keep = np.zeros_like(candidates)
    for i, j in zip(*np.nonzero(candidates & (scores >= threshold))):
        best_of_i_in_shop_j = (symmetric[i] * (shops == shops[j])).max()
        best_of_j_in_shop_i = (symmetric[j] * (shops == shops[i])).max()
        if best_of_i_in_shop_j <= symmetric[i, j] and best_of_j_in_shop_i <= symmetric[i, j]:
            keep[i, j] = True
    return keep
