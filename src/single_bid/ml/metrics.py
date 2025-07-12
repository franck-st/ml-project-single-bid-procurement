"""metrics"""

import numpy as np


def accuracy(y, pred):
    return np.mean(np.asarray(y) == np.asarray(pred))


def mae(y, pred):
    return np.mean(np.abs(np.asarray(y) - np.asarray(pred)))


def macro_f1(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    scores = []
    for c in np.unique(np.concatenate([y, pred])):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        scores.append(2 * tp / (2 * tp + fp + fn))
    return np.mean(scores)


def precision_recall(y, score):
    order = np.argsort(-score, kind="stable")
    y, score = np.asarray(y)[order], score[order]
    tp = np.cumsum(y)

    # equal scores make one single point
    last = np.r_[np.where(np.diff(score))[0], len(y) - 1]
    precision = tp[last] / (last + 1)
    recall = tp[last] / tp[-1]
    return precision, recall, score[last]


def best_threshold(y, score):
    """threshold with the best f1"""
    precision, recall, thresholds = precision_recall(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return thresholds[np.argmax(f1)]


def average_precision(y, score):
    """area under precision-recall"""
    precision, recall, _ = precision_recall(y, score)
    return np.sum(np.diff(np.r_[0, recall]) * precision)
