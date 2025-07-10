"""multinomial naive bayes"""

import numpy as np


class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing

    def fit(self, X, y):
        self.classes, y = np.unique(y, return_inverse=True)
        counts = np.array([np.asarray(X[y == c].sum(axis=0)).ravel()
                           for c in range(len(self.classes))])
        smoothed = counts + self.alpha
        self.log_p = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        self.log_prior = np.log(np.bincount(y) / len(y))
        return self

    def predict_proba(self, X):
        # P(class | x) is prior x product of the word probabilities, in logs
        joint = np.asarray(X @ self.log_p.T) + self.log_prior
        joint -= joint.max(axis=1, keepdims=True)
        p = np.exp(joint)
        return p / p.sum(axis=1, keepdims=True)
