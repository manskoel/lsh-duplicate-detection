"""Pair features for the duplicate classifier and the pair rules.

"""
import re

import numpy as np

from representations import msmp_plus_tokens, rare_tokens, shingles, title_words

UNKNOWN = 0.5  # value of an agreement feature when one of the two values is missing

FEATURE_NAMES = [
    'both_have_code', 'codes_equal', 'code_common_prefix', 'code_shingle_jaccard',
    'share_any_code_candidate', 'code_in_other_candidates', 'title_word_jaccard',
    'title_shingle_jaccard', 'model_word_jaccard', 'brand_agrees', 'size_agrees',
    'resolution_agrees', 'refresh_agrees', 'panel_agrees', 'n_shared_keys',
    'shared_key_value_agreement', 'min_n_keys', 'code_containment', 'one_codeless',
    'rare_token_jaccard', 'n_shared_rare_tokens',
]


def prepare(products):
    """Precompute the per-product sets and values that the pair features use."""
    rare = rare_tokens(products)
    prepared = []
    for product, product_rare_tokens in zip(products, rare):
        title = re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', product['title'])).strip()
        code = product['code']
        prepared.append({
            'code': code,
            'codes_all': product['codes_all'],
            'code_shingles': shingles(code, 3) if code else set(),
            'title_words': title_words(product),
            'title_shingles': shingles(title, 3),
            'model_words': msmp_plus_tokens(product),
            'key_values': {re.sub(r'[^a-z]', '', key.lower()): re.sub(r'[^a-z0-9.]', '', value)
                           for key, value in product['features'].items()},
            'brand': product['brand'],
            'specs': product['specs'],
            'rare': product_rare_tokens,
        })
    return prepared


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def agreement(a, b):
    if a is None or b is None:
        return UNKNOWN
    return 1.0 if a == b else 0.0


def common_prefix_fraction(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k / max(len(a), len(b))


def code_occurs_in(code, other_candidates):
    return bool(code) and any(code in c or c in code for c in other_candidates if len(c) >= 5)


def containment(a, b):
    """Length ratio if one code contains the other ('un46es6580' in
    'un46es6580fxza'), else 0."""
    if min(len(a), len(b)) >= 5 and (a in b or b in a):
        return min(len(a), len(b)) / max(len(a), len(b))
    return 0.0


def pair_features(a, b):
    """Feature vector of a product pair, in the order of FEATURE_NAMES."""
    code_a, code_b = a['code'], b['code']
    both_have_code = code_a is not None and code_b is not None
    shared_keys = a['key_values'].keys() & b['key_values'].keys()
    if shared_keys:
        key_value_agreement = sum(a['key_values'][k] == b['key_values'][k]
                                  for k in shared_keys) / len(shared_keys)
    else:
        key_value_agreement = UNKNOWN
    return [
        float(both_have_code),
        float(both_have_code and code_a == code_b),
        common_prefix_fraction(code_a, code_b) if both_have_code else 0.0,
        jaccard(a['code_shingles'], b['code_shingles']),
        float(bool(a['codes_all'] & b['codes_all'])),
        float(code_occurs_in(code_a, b['codes_all']) or code_occurs_in(code_b, a['codes_all'])),
        jaccard(a['title_words'], b['title_words']),
        jaccard(a['title_shingles'], b['title_shingles']),
        jaccard(a['model_words'], b['model_words']),
        agreement(a['brand'], b['brand']),
        agreement(a['specs']['size'], b['specs']['size']),
        agreement(a['specs']['res'], b['specs']['res']),
        agreement(a['specs']['hz'], b['specs']['hz']),
        agreement(a['specs']['panel'], b['specs']['panel']),
        len(shared_keys),
        key_value_agreement,
        min(len(a['key_values']), len(b['key_values'])),
        containment(code_a, code_b) if both_have_code else 0.0,
        float((code_a is None) != (code_b is None)),
        jaccard(a['rare'], b['rare']),
        float(len(a['rare'] & b['rare'])),
    ]


def feature_matrix(prepared, pairs_i, pairs_j):
    return np.array([pair_features(prepared[i], prepared[j]) for i, j in zip(pairs_i, pairs_j)])


def rule_mask(products):
    """Upper-triangular matrix of pairs that pass the two rules:
    the products come from different shops, and their brands do not conflict
    (a missing brand never conflicts)."""
    shops = np.array([p['shop'] for p in products])
    brands = np.array([p['brand'] or '' for p in products])
    known = brands != ''
    same_shop = shops[:, None] == shops[None, :]
    brand_conflict = known[:, None] & known[None, :] & (brands[:, None] != brands[None, :])
    return np.triu(~same_shop & ~brand_conflict, k=1)
