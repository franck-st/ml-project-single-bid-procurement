import numpy as np
from scipy import sparse

from single_bid.ml.perceptron import Perceptron

# three groups of points, easy to separate
rng = np.random.default_rng(0)
CENTERS = np.array([[3, 0], [0, 3], [-3, -3]])
LABELS = np.array(["03", "45", "90"])
y_id = rng.integers(0, 3, 300)
X = sparse.csr_matrix(CENTERS[y_id] + rng.normal(scale=0.5, size=(300, 2)))
y = LABELS[y_id]


def test_perceptron():
    assert np.mean(Perceptron().fit(X, y).predict(X) == y) > 0.97
