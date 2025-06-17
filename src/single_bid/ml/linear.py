"""ridge, same loss as sklearn (b not penalised)"""

import numpy as np


def ridge_closed_form(X, y, alpha=1.0):
    """closed form, small X only"""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc = X - x_mean
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xc.T @ (y - y_mean))
    return w, y_mean - x_mean @ w


def loss(w, b, X, y, alpha):
    r = X @ w + b - y
    return (r @ r + alpha * (w @ w)) / (2 * len(y))


def gradient(w, b, X, y, alpha):
    r = X @ w + b - y
    return (X.T @ r + alpha * w) / len(y), r.mean()
