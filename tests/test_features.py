import numpy as np

from single_bid.ml import features


def test_polynomial():
    z = np.array([1.0, 2.0])
    np.testing.assert_allclose(features.polynomial(z, 3), [[1, 1, 1], [2, 4, 8]])


def test_cross():
    out = features.cross(np.array(["45"]), np.array(["Procédure adaptée"]))
    assert out[0] == "45|Procédure adaptée"


def test_polynomial_clips_outliers():
    out = features.polynomial(np.array([100.0]), 2)
    np.testing.assert_allclose(out, [[3, 9]])
