import numpy as np


def kfold(n, k=5, seed=0):
    """k folds"""
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        train = np.concatenate(folds[:i] + folds[i + 1:])
        yield train, folds[i]
