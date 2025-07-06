"""pca with the covariance, not too many columns"""

import numpy as np
from scipy import sparse


class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        n = X.shape[0]
        self.mean = np.asarray(X.mean(axis=0)).ravel()
        # cov = X^T X / n - mean mean^T, so X stays sparse
        XtX = X.T @ X
        if sparse.issparse(XtX):
            XtX = XtX.toarray()
        cov = (XtX - n * np.outer(self.mean, self.mean)) / (n - 1)
        values, vectors = np.linalg.eigh(cov)
        order = np.argsort(values)[::-1][: self.n_components]
        self.components = vectors[:, order].T
        self.explained_ratio = values[order] / np.trace(cov)
        return self

    def transform(self, X):
        return np.asarray(X @ self.components.T) - self.mean @ self.components.T
