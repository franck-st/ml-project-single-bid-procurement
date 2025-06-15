import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from single_bid.ml import metrics

rng = np.random.default_rng(0)


def test_macro_f1_like_sklearn():
    y = rng.integers(0, 5, 300)
    pred = rng.integers(0, 4, 300)
    assert np.isclose(metrics.macro_f1(y, pred), f1_score(y, pred, average="macro"))


def test_average_precision_like_sklearn():
    y = rng.integers(0, 2, 500)
    # rounded so that there are ties
    score = np.round(rng.random(500) + 0.3 * y, 1)
    assert np.isclose(metrics.average_precision(y, score), average_precision_score(y, score))
