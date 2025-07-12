"""only one bid or not ?"""

import numpy as np

from common import CountFeatures, get
from single_bid.ml import metrics, stats
from single_bid.ml.naive_bayes import NaiveBayes
from single_bid.ml.tree import DecisionTree


def load_data():
    train, offers = get("train", "single_bid")
    valid, offers_v = get("valid", "single_bid")
    return train, (offers == 1).astype(int), valid, (offers_v == 1).astype(int)


def report(name, yv, score, unseen):
    low, high = stats.bootstrap(metrics.average_precision, yv, score, n=100)
    print(f"{name:18s} AP {metrics.average_precision(yv, score):.3f} [{low:.3f}, {high:.3f}]"
          f"   new subjects only: {metrics.average_precision(yv[unseen], score[unseen]):.3f}")


if __name__ == "__main__":
    train, y, valid, yv = load_data()
    seen = set(s.lower() for s in train["objet"])
    unseen = np.array([s.lower() not in seen for s in valid["objet"]])
    print(f"validation: {len(yv)} contracts, {100 * unseen.mean():.0f} % with a subject never seen")

    feats = CountFeatures().fit(train)
    X, Xv = feats.transform(train), feats.transform(valid)

    for alpha in [0.1, 0.5, 1.0, 3.0]:
        score = NaiveBayes(alpha=alpha).fit(X, y).predict_proba(Xv)[:, 1]
        report(f"bayes alpha={alpha}", yv, score, unseen)

    T, Tv = feats.table(train).toarray(), feats.table(valid).toarray()
    for depth in [4, 6, 8]:
        score = DecisionTree(max_depth=depth).fit(T, y).predict_proba(Tv)
        report(f"tree depth={depth}", yv, score, unseen)

    nb = NaiveBayes(alpha=1.0).fit(X, y)
    score = nb.predict_proba(Xv)[:, 1]
    t = metrics.best_threshold(yv, score)
    pred = score >= t
    print(f"\nthreshold with the best F1 (bayes): {t:.2f}"
          f"  precision {yv[pred].mean():.3f}  recall {pred[yv == 1].mean():.3f}")

    words = np.array(sorted(feats.tfidf.vocab, key=feats.tfidf.vocab.get))
    weight = (nb.log_p[1] - nb.log_p[0])[: len(words)]
    often = np.asarray(X[:, : len(words)].sum(axis=0)).ravel() > 200
    order = np.argsort(np.where(often, weight, -np.inf))[::-1]
    print("words towards a single bid:", ", ".join(words[order[:10]]))
    order = np.argsort(np.where(often, weight, np.inf))
    print("words towards competition: ", ", ".join(words[order[:10]]))
