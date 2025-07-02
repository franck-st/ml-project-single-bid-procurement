import time

import numpy as np

from common import Features, get
from single_bid.ml import metrics, stats
from single_bid.ml.perceptron import Perceptron
from single_bid.ml.softmax import Softmax
from single_bid.ml.svm import LinearSVM


def load_matrices():
    train, y = get("train", "sector")
    valid, yv = get("valid", "sector")
    feats = Features(only_text=True).fit(train)
    return feats.transform(train), y, feats.transform(valid), yv


def evaluate(name, model, X, y, Xv, yv):
    start = time.time()
    model.fit(X, y)
    pred = model.predict(Xv)
    low, high = stats.bootstrap(metrics.accuracy, yv, pred, n=100)
    print(f"{name:11s} accuracy {metrics.accuracy(yv, pred):.3f} [{low:.3f}, {high:.3f}]"
          f"  macro F1 {metrics.macro_f1(yv, pred):.3f}  ({time.time() - start:.0f} s)")
    return pred


if __name__ == "__main__":
    X, y, Xv, yv = load_matrices()
    print(X.shape, len(np.unique(y)), "divisions")
    evaluate("perceptron", Perceptron(epochs=5), X, y, Xv, yv)
    evaluate("softmax", Softmax(), X, y, Xv, yv)
    evaluate("svm", LinearSVM(), X, y, Xv, yv)
