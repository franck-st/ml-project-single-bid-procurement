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


def largest_eigenvalue(X, n_iter=30):
    """power iteration, for the step size"""
    v = np.ones(X.shape[1])
    for _ in range(n_iter):
        v = X.T @ (X @ v)
        norm = np.linalg.norm(v)
        v = v / norm
    return norm / X.shape[0]


class RidgeGD:
    """gradient descent + nesterov"""

    def __init__(self, alpha=1.0, n_iter=500):
        self.alpha = alpha
        self.n_iter = n_iter

    def fit(self, X, y):
        n = len(y)
        # +1 for the intercept column
        step = 1 / (largest_eigenvalue(X) + 1 + self.alpha / n)
        w, b = np.zeros(X.shape[1]), y.mean()
        w_old, b_old = w, b
        self.history = []

        for i in range(self.n_iter):
            beta = i / (i + 3)
            z_w = w + beta * (w - w_old)
            z_b = b + beta * (b - b_old)
            g_w, g_b = gradient(z_w, z_b, X, y, self.alpha)
            w_old, b_old = w, b
            w = z_w - step * g_w
            b = z_b - step * g_b
            if i % 50 == 0:
                self.history.append(loss(w, b, X, y, self.alpha))

        self.w, self.b = w, b
        return self

    def predict(self, X):
        return X @ self.w + self.b
