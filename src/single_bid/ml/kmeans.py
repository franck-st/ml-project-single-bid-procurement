"""kmeans with ++ init"""

import numpy as np
from scipy import sparse


def squared_distances(X, C):
    """distances to the centers, sparse ok"""
    if sparse.issparse(X):
        x2 = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    else:
        x2 = np.sum(X ** 2, axis=1)
    d = x2[:, None] - 2 * np.asarray(X @ C.T) + np.sum(C ** 2, axis=1)[None, :]
    return np.maximum(d, 0)


def dense_row(X, i):
    row = X[i]
    return row.toarray().ravel() if sparse.issparse(row) else row


class KMeans:
    def __init__(self, k=8, n_iter=50, seed=0):
        self.k = k
        self.n_iter = n_iter
        self.seed = seed

    def init_centers(self, X):
        rng = np.random.default_rng(self.seed)
        centers = [dense_row(X, rng.integers(X.shape[0]))]
        d = squared_distances(X, centers[0][None, :]).ravel()
        for _ in range(self.k - 1):
            # far points have more chance to be chosen
            i = rng.choice(X.shape[0], p=d / d.sum())
            centers.append(dense_row(X, i))
            d = np.minimum(d, squared_distances(X, centers[-1][None, :]).ravel())
        return np.array(centers)

    def fit(self, X):
        C = self.init_centers(X)
        labels = None
        for it in range(self.n_iter):
            D = squared_distances(X, C)
            new = D.argmin(axis=1)
            if labels is not None and np.all(new == labels):
                break
            labels = new
            for j in range(self.k):
                members = labels == j
                if members.any():
                    C[j] = np.asarray(X[members].mean(axis=0)).ravel()
        self.centers = C
        self.labels = labels
        self.inertia = D[np.arange(len(labels)), labels].sum()
        return self

    def predict(self, X):
        return squared_distances(X, self.centers).argmin(axis=1)
