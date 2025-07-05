import numpy as np
from sklearn.decomposition import PCA as SkPCA

from single_bid.ml.pca import PCA

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))


def test_pca_like_sklearn_up_to_sign():
    ours = PCA(2).fit(X)
    ref = SkPCA(2).fit(X)
    np.testing.assert_allclose(np.abs(ours.transform(X)), np.abs(ref.transform(X)))
    np.testing.assert_allclose(ours.explained_ratio, ref.explained_variance_ratio_)
