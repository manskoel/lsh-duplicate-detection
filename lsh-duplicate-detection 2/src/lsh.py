"""Own implementation of MinHash signatures and banding LSH.

MinHash: for random hash functions h_k(x) = (a_k * x + b_k) mod p, the
signature of a token set S is the vector (min_{x in S} h_k(x))_k. Two sets get
the same value in one row with probability equal to their Jaccard similarity.

Banding: the n signature rows are split into b = n // r bands of r rows. Two
products become a candidate pair if all r rows agree in at least one band,
which happens with probability 1 - (1 - s^r)^b for Jaccard similarity s.
"""
import numpy as np

PRIME = 2_147_483_647  # 2^31 - 1, larger than any token id


class MinHasher:
    def __init__(self, n_hashes, seed=0):
        rng = np.random.default_rng(seed)
        self.n_hashes = n_hashes
        self.a = rng.integers(1, PRIME, size=n_hashes, dtype=np.int64)
        self.b = rng.integers(0, PRIME, size=n_hashes, dtype=np.int64)

    def signatures(self, token_sets):
        """(n_hashes x n_products) signature matrix. A product with an empty
        token set gets a column of -1 and is never put in a bucket."""
        token_ids = {}
        signatures = np.full((self.n_hashes, len(token_sets)), -1, dtype=np.int64)
        for column, tokens in enumerate(token_sets):
            if not tokens:
                continue
            ids = np.array([token_ids.setdefault(t, len(token_ids) + 1) for t in sorted(tokens)],
                           dtype=np.int64)
            hashes = (self.a[:, None] * ids[None, :] + self.b[:, None]) % PRIME
            signatures[:, column] = hashes.min(axis=1)
        return signatures


def lsh_candidates(signatures, rows_per_band):
    """Boolean upper-triangular matrix C with C[i, j] = True (i < j) when
    products i and j fall in the same bucket in at least one band.

    A bucket is the exact r-row band vector, so there are no accidental
    bucket collisions between different band vectors.
    """
    n_rows, n_products = signatures.shape
    n_bands = n_rows // rows_per_band
    hashed = np.flatnonzero(signatures[0] >= 0)  # products with a non-empty set
    candidates = np.zeros((n_products, n_products), dtype=bool)
    for band in range(n_bands):
        rows = slice(band * rows_per_band, (band + 1) * rows_per_band)
        band_vectors = np.ascontiguousarray(signatures[rows, hashed].T)
        _, bucket_of = np.unique(band_vectors, axis=0, return_inverse=True)
        for bucket_members in group_indices(bucket_of.ravel()):
            if len(bucket_members) > 1:
                members = hashed[bucket_members]
                candidates[np.ix_(members, members)] = True
    return np.triu(candidates, k=1)


def group_indices(labels):
    """Split range(len(labels)) into groups of equal label."""
    order = np.argsort(labels, kind='stable')
    boundaries = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, boundaries)

