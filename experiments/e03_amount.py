"""amount with my ridge"""

import time

import numpy as np

from common import Features, get
from single_bid.ml import linear, metrics, stats


def load_matrices(**options):
    train, amounts = get("train", "amount")
    valid, amounts_v = get("valid", "amount")
    feats = Features(**options).fit(train)
    X, Xv = feats.transform(train), feats.transform(valid)
    return X, np.log10(amounts), Xv, np.log10(amounts_v)


def number_of_steps(X, y, Xv, yv):
    print("gradient descent, alpha = 3")
    for n_iter in [100, 300, 1000]:
        start = time.time()
        model = linear.RidgeGD(alpha=3, n_iter=n_iter).fit(X, y)
        mae = metrics.mae(yv, model.predict(Xv))
        print(f"  {n_iter:5d} steps: MAE {mae:.4f}  ({time.time() - start:.0f} s)")


def feature_maps():
    print("feature maps, 600 steps")
    options = {
        "none": {},
        "polynomial degree 3": {"degree": 3},
        "division x procedure": {"crosses": [("division", "procedure")]},
        "both": {"degree": 3, "crosses": [("division", "procedure")]},
    }
    for name, opts in options.items():
        X, y, Xv, yv = load_matrices(**opts)
        model = linear.RidgeGD(alpha=3, n_iter=600).fit(X, y)
        pred = model.predict(Xv)
        low, high = stats.bootstrap(metrics.mae, yv, pred)
        print(f"  {name:22s} MAE {metrics.mae(yv, pred):.4f}  [{low:.4f}, {high:.4f}]")


if __name__ == "__main__":
    X, y, Xv, yv = load_matrices()
    print("features:", X.shape[1])
    number_of_steps(X, y, Xv, yv)
    feature_maps()
