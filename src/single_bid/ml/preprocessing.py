"""columns to numbers, fit on train only"""

import numpy as np
from scipy import sparse


class OneHot:
    def __init__(self, min_count=20):
        self.min_count = min_count

    def fit(self, values):
        cats, counts = np.unique(values.astype(str), return_counts=True)
        # rare categories are dropped, they would only add noise
        self.index = {c: i for i, c in enumerate(cats[counts >= self.min_count])}
        return self

    def transform(self, values):
        cols = np.array([self.index.get(v, -1) for v in values.astype(str)])
        rows = np.flatnonzero(cols >= 0)  # unknown value -> a line of zeros
        data = np.ones(len(rows))
        return sparse.csr_matrix((data, (rows, cols[rows])), shape=(len(values), len(self.index)))


class Scaler:
    """center and reduce, nan -> mean"""

    def fit(self, x):
        self.mean = np.nanmean(x)
        self.std = np.nanstd(x) or 1.0
        return self

    def transform(self, x):
        z = (x - self.mean) / self.std
        return np.nan_to_num(z)
