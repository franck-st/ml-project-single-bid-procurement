import numpy as np
from scipy import sparse

from single_bid.ml import softmax
from single_bid.ml.perceptron import Perceptron
from single_bid.ml.softmax import Softmax
from single_bid.ml.svm import LinearSVM

# three groups of points, easy to separate
rng = np.random.default_rng(0)
CENTERS = np.array([[3, 0], [0, 3], [-3, -3]])
LABELS = np.array(["03", "45", "90"])
y_id = rng.integers(0, 3, 300)
X = sparse.csr_matrix(CENTERS[y_id] + rng.normal(scale=0.5, size=(300, 2)))
y = LABELS[y_id]


def test_perceptron():
    assert np.mean(Perceptron().fit(X, y).predict(X) == y) > 0.97


def test_softmax():
    model = Softmax(lr=1.0, epochs=20, batch=32).fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.97
    assert model.history[-1] < model.history[0]


def test_softmax_gradient():
    W, b = rng.normal(size=(2, 3)), rng.normal(size=3)
    _, g_W, _ = softmax.loss_and_gradient(W, b, X[:20], y_id[:20], 0.1)
    eps = 1e-6
    for i in range(2):
        for j in range(3):
            step = np.zeros_like(W)
            step[i, j] = eps
            up = softmax.loss_and_gradient(W + step, b, X[:20], y_id[:20], 0.1)[0]
            down = softmax.loss_and_gradient(W - step, b, X[:20], y_id[:20], 0.1)[0]
            assert np.isclose((up - down) / (2 * eps), g_W[i, j], rtol=1e-4)


def test_svm():
    model = LinearSVM(lr=0.1, epochs=20, batch=32).fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.97
