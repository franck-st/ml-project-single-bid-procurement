import numpy as np
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB

from single_bid.ml.naive_bayes import NaiveBayes
from single_bid.ml.tree import DecisionTree

rng = np.random.default_rng(3)


def test_naive_bayes_like_sklearn():
    X = sparse.csr_matrix(rng.poisson(0.5, size=(200, 30)).astype(float))
    y = rng.integers(0, 2, 200)
    ours = NaiveBayes(alpha=0.5).fit(X, y).predict_proba(X)
    ref = MultinomialNB(alpha=0.5).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(ours, ref)


def test_tree_learns_an_and():
    X = rng.integers(0, 2, size=(400, 3))
    y = X[:, 0] & X[:, 2]
    tree = DecisionTree(max_depth=3, min_leaf=5).fit(X, y)
    assert np.all((tree.predict_proba(X) > 0.5) == y)
