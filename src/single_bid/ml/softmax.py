"""softmax with mini batches"""

import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # avoids overflow in exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def loss_and_gradient(W, b, X, y, alpha):
    """loss and gradients, y = class index"""
    n = len(y)
    P = softmax(np.asarray(X @ W) + b)
    loss = -np.mean(np.log(P[np.arange(n), y] + 1e-12)) + alpha / 2 * np.sum(W ** 2)
    P[np.arange(n), y] -= 1  # now P - Y
    g_W = X.T @ P / n + alpha * W
    g_b = P.mean(axis=0)
    return loss, g_W, g_b


class Softmax:
    def __init__(self, lr=50.0, alpha=1e-6, epochs=10, batch=256, seed=0):
        self.lr = lr
        self.alpha = alpha
        self.epochs = epochs
        self.batch = batch
        self.seed = seed

    def fit(self, X, y):
        X = X.tocsr()
        self.classes, y = np.unique(y, return_inverse=True)
        self.W = np.zeros((X.shape[1], len(self.classes)))
        self.b = np.zeros(len(self.classes))
        rng = np.random.default_rng(self.seed)
        self.history = []

        for epoch in range(self.epochs):
            order = rng.permutation(X.shape[0])
            lr = self.lr / (1 + 0.3 * epoch)  # smaller steps at the end
            losses = []
            for start in range(0, len(order), self.batch):
                idx = order[start:start + self.batch]
                loss, g_W, g_b = loss_and_gradient(self.W, self.b, X[idx], y[idx], self.alpha)
                self.W -= lr * g_W
                self.b -= lr * g_b
                losses.append(loss)
            self.history.append(np.mean(losses))
        return self

    def predict_proba(self, X):
        return softmax(np.asarray(X @ self.W) + self.b)

    def predict(self, X):
        return self.classes[np.argmax(X @ self.W + self.b, axis=1)]
