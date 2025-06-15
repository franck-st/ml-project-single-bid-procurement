"""baselines and sklearn scores"""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier

from common import Features, get
from single_bid.ml import metrics
from single_bid.ml.cv import kfold


def sector():
    train, y = get("train", "sector")
    valid, yv = get("valid", "sector")
    values, counts = np.unique(y, return_counts=True)
    naive = np.full(len(yv), values[counts.argmax()])

    feats = Features(only_text=True).fit(train)
    model = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=20, tol=None, random_state=0, n_jobs=-1)
    model.fit(feats.transform(train), y)
    pred = model.predict(feats.transform(valid))

    for name, p in [("naive", naive), ("sklearn", pred)]:
        print(f"sector {name:8s} accuracy {metrics.accuracy(yv, p):.3f}  macro F1 {metrics.macro_f1(yv, p):.3f}")


def amount():
    train, amounts = get("train", "amount")
    valid, amounts_v = get("valid", "amount")
    y, yv = np.log10(amounts), np.log10(amounts_v)

    feats = Features().fit(train)
    X, Xv = feats.transform(train), feats.transform(valid)

    # choose alpha with a 5-fold cross validation on a sample, it's faster
    sample = np.random.default_rng(0).choice(len(y), 30000, replace=False)
    Xs, ys = X[sample], y[sample]
    best = None
    for alpha in [0.3, 1, 3, 10]:
        scores = [
            metrics.mae(ys[te], Ridge(alpha=alpha).fit(Xs[tr], ys[tr]).predict(Xs[te]))
            for tr, te in kfold(len(ys), 5)
        ]
        print(f"  alpha {alpha}: {np.mean(scores):.4f} +- {np.std(scores):.4f}")
        if best is None or np.mean(scores) < best[0]:
            best = (np.mean(scores), alpha)

    model = Ridge(alpha=best[1]).fit(X, y)
    print(f"amount naive    MAE {metrics.mae(yv, np.median(y)):.3f}")
    print(f"amount sklearn  MAE {metrics.mae(yv, model.predict(Xv)):.3f} (alpha {best[1]})")


def single_bid():
    train, offers = get("train", "single_bid")
    valid, offers_v = get("valid", "single_bid")
    y, yv = (offers == 1).astype(int), (offers_v == 1).astype(int)

    feats = Features().fit(train)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(feats.transform(train), y)
    score = model.predict_proba(feats.transform(valid))[:, 1]

    print(f"single bid naive   AP {yv.mean():.3f}")
    print(f"single bid sklearn AP {metrics.average_precision(yv, score):.3f}")


if __name__ == "__main__":
    sector()
    amount()
    single_bid()
