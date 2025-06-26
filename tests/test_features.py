import numpy as np

from single_bid.ml import features


def test_polynomial():
    z = np.array([1.0, 2.0])
    np.testing.assert_allclose(features.polynomial(z, 3), [[1, 1, 1], [2, 4, 8]])


def test_cross():
    out = features.cross(np.array(["45"]), np.array(["Procédure adaptée"]))
    assert out[0] == "45|Procédure adaptée"
