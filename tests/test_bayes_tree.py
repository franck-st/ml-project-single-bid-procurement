import numpy as np
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB

from single_bid.ml.naive_bayes import NaiveBayes

rng = np.random.default_rng(3)


def test_naive_bayes_like_sklearn():
    X = sparse.csr_matrix(rng.poisson(0.5, size=(200, 30)).astype(float))
    y = rng.integers(0, 2, 200)
    ours = NaiveBayes(alpha=0.5).fit(X, y).predict_proba(X)
    ref = MultinomialNB(alpha=0.5).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(ours, ref)
