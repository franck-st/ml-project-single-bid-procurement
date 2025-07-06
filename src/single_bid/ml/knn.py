import numpy as np


def knn_predict(X_train, y_train, X, k=5, batch=500):
    classes, y_id = np.unique(y_train, return_inverse=True)
    pred = []
    for start in range(0, X.shape[0], batch):
        # one batch at a time, the full similarity matrix does not fit in memory
        sim = (X[start:start + batch] @ X_train.T).toarray()
        nearest = np.argpartition(-sim, k, axis=1)[:, :k]
        for row in nearest:
            pred.append(np.bincount(y_id[row]).argmax())
    return classes[pred]
