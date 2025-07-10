"""small gini tree, 0/1 features"""

import numpy as np


def gini(positives, total):
    p = positives / np.maximum(total, 1)
    return 2 * p * (1 - p)


class DecisionTree:
    def __init__(self, max_depth=6, min_leaf=200):
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.root = self.grow(X, y, np.arange(len(y)), depth=0)
        return self

    def grow(self, X, y, idx, depth):
        ys = y[idx]
        node = {"p": float(ys.mean()), "n": len(idx)}
        if depth == self.max_depth or len(idx) < 2 * self.min_leaf:
            return node

        # for every column at once: size and positives of the side where x = 1
        Xs = X[idx]
        n1 = Xs.sum(axis=0)
        pos1 = ys @ Xs
        n0 = len(idx) - n1
        pos0 = ys.sum() - pos1
        score = (n1 * gini(pos1, n1) + n0 * gini(pos0, n0)) / len(idx)
        score[(n1 < self.min_leaf) | (n0 < self.min_leaf)] = np.inf

        j = int(np.argmin(score))
        if not score[j] < gini(ys.sum(), len(idx)) - 1e-7:
            return node
        side = Xs[:, j] > 0.5
        node["feature"] = j
        node["yes"] = self.grow(X, y, idx[side], depth + 1)
        node["no"] = self.grow(X, y, idx[~side], depth + 1)
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        out = np.empty(len(X))

        def walk(node, idx):
            if "feature" not in node:
                out[idx] = node["p"]
                return
            side = X[idx, node["feature"]] > 0.5
            walk(node["yes"], idx[side])
            walk(node["no"], idx[~side])

        walk(self.root, np.arange(len(X)))
        return out
