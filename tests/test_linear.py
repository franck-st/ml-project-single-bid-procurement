import numpy as np
from sklearn.linear_model import Ridge

from single_bid.ml import linear

rng = np.random.default_rng(1)
X = rng.normal(size=(100, 5))
y = X @ np.array([1.0, -2.0, 0.0, 0.5, 3.0]) + 4 + rng.normal(scale=0.1, size=100)


def test_closed_form_like_sklearn():
    w, b = linear.ridge_closed_form(X, y, alpha=2.0)
    ref = Ridge(alpha=2.0).fit(X, y)
    np.testing.assert_allclose(w, ref.coef_)
    assert np.isclose(b, ref.intercept_)


def test_gradient_with_finite_differences():
    w, b = rng.normal(size=5), 0.3
    gw, gb = linear.gradient(w, b, X, y, 2.0)
    eps = 1e-6
    for j in range(5):
        step = np.zeros(5)
        step[j] = eps
        num = (linear.loss(w + step, b, X, y, 2.0) - linear.loss(w - step, b, X, y, 2.0)) / (2 * eps)
        assert np.isclose(num, gw[j], rtol=1e-4)
    num_b = (linear.loss(w, b + eps, X, y, 2.0) - linear.loss(w, b - eps, X, y, 2.0)) / (2 * eps)
    assert np.isclose(num_b, gb, rtol=1e-4)


def test_gradient_descent_reaches_the_closed_form():
    w, b = linear.ridge_closed_form(X, y, alpha=2.0)
    model = linear.RidgeGD(alpha=2.0, n_iter=300).fit(X, y)
    np.testing.assert_allclose(model.w, w, rtol=1e-3, atol=1e-4)
    assert np.isclose(model.b, b, rtol=1e-3)
