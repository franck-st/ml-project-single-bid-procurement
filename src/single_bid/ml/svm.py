import numpy as np


class LinearSVM:
    def __init__(self, lr=1.0, alpha=1e-6, epochs=10, batch=256, seed=0):
        self.lr = lr
        self.alpha = alpha
        self.epochs = epochs
        self.batch = batch
        self.seed = seed

    def fit(self, X, y):
        X = X.tocsr()
        self.classes, y = np.unique(y, return_inverse=True)
        k = len(self.classes)
        self.W = np.zeros((X.shape[1], k))
        self.b = np.zeros(k)
        rng = np.random.default_rng(self.seed)

        for epoch in range(self.epochs):
            order = rng.permutation(X.shape[0])
            lr = self.lr / (1 + 0.3 * epoch)
            for start in range(0, len(order), self.batch):
                idx = order[start:start + self.batch]
                Xb = X[idx]
                Y = -np.ones((len(idx), k))
                Y[np.arange(len(idx)), y[idx]] = 1
                margin = Y * (np.asarray(Xb @ self.W) + self.b)
                wrong = np.where(margin < 1, Y, 0)  # inside the margin or wrong side

                self.W *= 1 - lr * self.alpha
                self.W += lr * (Xb.T @ wrong) / len(idx)
                self.b += lr * wrong.mean(axis=0)
        return self

    def predict(self, X):
        return self.classes[np.argmax(X @ self.W + self.b, axis=1)]
