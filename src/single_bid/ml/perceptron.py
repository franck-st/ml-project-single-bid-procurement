import numpy as np


class Perceptron:
    def __init__(self, epochs=5, seed=0):
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y):
        X = X.tocsr()
        self.classes, y = np.unique(y, return_inverse=True)
        k = len(self.classes)
        W = np.zeros((X.shape[1], k))
        U = np.zeros_like(W)  # used to compute the average at the end
        b, ub = np.zeros(k), np.zeros(k)
        t = 1
        rng = np.random.default_rng(self.seed)

        for epoch in range(self.epochs):
            mistakes = 0
            for i in rng.permutation(X.shape[0]):
                start, end = X.indptr[i], X.indptr[i + 1]
                cols, vals = X.indices[start:end], X.data[start:end]
                pred = np.argmax(vals @ W[cols] + b)
                true = y[i]
                if pred != true:
                    mistakes += 1
                    W[cols, true] += vals
                    W[cols, pred] -= vals
                    U[cols, true] += t * vals
                    U[cols, pred] -= t * vals
                    b[true] += 1
                    b[pred] -= 1
                    ub[true] += t
                    ub[pred] -= t
                t += 1
            print(f"  epoch {epoch + 1}: {mistakes} mistakes")

        self.W = W - U / t
        self.b = b - ub / t
        return self

    def predict(self, X):
        return self.classes[np.argmax(X @ self.W + self.b, axis=1)]
