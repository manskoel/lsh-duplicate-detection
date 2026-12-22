"""Evaluation measures. All pair matrices are boolean and upper-triangular."""
import numpy as np


def gold_pairs(products):
    """True duplicate pairs: same modelID."""
    labels = np.array([p['label'] for p in products])
    return np.triu(labels[:, None] == labels[None, :], k=1)


def harmonic_mean(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def f1_score(predicted, gold):
    true_positives = (predicted & gold).sum()
    denominator = predicted.sum() + gold.sum()
    return 2 * true_positives / denominator if denominator else 0.0


def blocking_and_matching_scores(candidates, predicted, gold):
    """Blocking measures of the candidate set and matching measures of the
    final predictions.

    pair quality      PQ = duplicates among candidates / number of candidates
    pair completeness PC = duplicates among candidates / all duplicates
    F1*               harmonic mean of PQ and PC
    F1                harmonic mean of precision and recall of the predictions
    """
    n_comparisons = candidates.sum()
    n_duplicates = gold.sum()
    duplicates_found = (candidates & gold).sum()
    pq = duplicates_found / n_comparisons if n_comparisons else 0.0
    pc = duplicates_found / n_duplicates
    true_positives = (predicted & gold).sum()
    precision = true_positives / predicted.sum() if predicted.sum() else 0.0
    recall = true_positives / n_duplicates
    return dict(comparisons=int(n_comparisons), pq=pq, pc=pc, f1_star=harmonic_mean(pq, pc),
                precision=precision, recall=recall, f1=harmonic_mean(precision, recall))
