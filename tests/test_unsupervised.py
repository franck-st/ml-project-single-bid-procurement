import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA as SkPCA

from single_bid.ml.kmeans import KMeans
from single_bid.ml.knn import knn_predict
from single_bid.ml.pca import PCA

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))


def test_pca_like_sklearn_up_to_sign():
    ours = PCA(2).fit(X)
    ref = SkPCA(2).fit(X)
    np.testing.assert_allclose(np.abs(ours.transform(X)), np.abs(ref.transform(X)))
    np.testing.assert_allclose(ours.explained_ratio, ref.explained_variance_ratio_)


def test_kmeans_finds_three_groups():
    centers = np.array([[0, 0], [10, 0], [0, 10]])
    truth = rng.integers(0, 3, 150)
    pts = centers[truth] + rng.normal(size=(150, 2))
    labels = KMeans(k=3).fit(pts).labels
    # same groups, the numbers can be in another order
    assert len(set(zip(truth, labels))) == 3


def test_knn():
    train = sparse.csr_matrix(np.array([[1.0, 0], [0.9, 0.1], [0, 1.0], [0.1, 0.9]]))
    y = np.array(["a", "a", "b", "b"])
    pred = knn_predict(train, y, sparse.csr_matrix(np.array([[1.0, 0.05]])), k=2)
    assert pred[0] == "a"
