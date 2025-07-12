"""only one bid or not ?"""

import numpy as np

from common import CountFeatures, Features, get
from single_bid.ml import metrics, stats
from single_bid.ml.naive_bayes import NaiveBayes
from single_bid.ml.softmax import Softmax
from single_bid.ml.tree import DecisionTree


def load_data():
    train, offers = get("train", "single_bid")
    valid, offers_v = get("valid", "single_bid")
    return train, (offers == 1).astype(int), valid, (offers_v == 1).astype(int)


def report(name, yv, score, unseen):
    low, high = stats.bootstrap(metrics.average_precision, yv, score, n=100)
    print(f"{name:20s} AP {metrics.average_precision(yv, score):.3f} [{low:.3f}, {high:.3f}]"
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

    # logistic regression is just my softmax with two classes, on the same features as scikit-learn
    full = Features().fit(train)
    X, Xv = full.transform(train), full.transform(valid)
    logreg = Softmax(lr=2.0, epochs=30).fit(X, y)
    score = logreg.predict_proba(Xv)[:, 1]
    report("logistic regression", yv, score, unseen)

    t = metrics.best_threshold(yv, score)
    pred = score >= t
    print(f"\nthreshold with the best F1: {t:.2f}"
          f"  precision {yv[pred].mean():.3f}  recall {pred[yv == 1].mean():.3f}")

    words = np.array(sorted(full.tfidf.vocab, key=full.tfidf.vocab.get))
    weight = (logreg.W[:, 1] - logreg.W[:, 0])[: len(words)]  # the text columns come first
    often = np.asarray(full.tfidf.counts(train["objet"]).sum(axis=0)).ravel() > 200
    order = np.argsort(np.where(often, weight, -np.inf))[::-1]
    print("words towards a single bid:", ", ".join(words[order[:10]]))
    order = np.argsort(np.where(often, weight, np.inf))
    print("words towards competition: ", ", ".join(words[order[:10]]))
