"""scores on the test set"""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier

from common import CountFeatures, Features, get
from single_bid.ml import linear, metrics, stats
from single_bid.ml.naive_bayes import NaiveBayes
from single_bid.ml.perceptron import Perceptron
from single_bid.ml.softmax import Softmax
from single_bid.ml.svm import LinearSVM
from single_bid.ml.tree import DecisionTree


def new_subjects(train, test):
    seen = set(s.lower() for s in train["objet"])
    return np.array([s.lower() not in seen for s in test["objet"]])


def report(name, metric, y, pred, new):
    low, high = stats.bootstrap(metric, y, pred, n=100)
    print(f"  {name:22s} {metric(y, pred):.3f} [{low:.3f}, {high:.3f}]   new subjects only: {metric(y[new], pred[new]):.3f}")


def sector():
    train, y = get("train", "sector")
    test, yt = get("test", "sector")
    new = new_subjects(train, test)
    print(f"sector, {len(yt)} contracts ({100 * new.mean():.0f} % new subjects), accuracy")

    values, counts = np.unique(y, return_counts=True)
    preds = {"naive": np.full(len(yt), values[counts.argmax()])}
    feats = Features(only_text=True).fit(train)
    X, Xt = feats.transform(train), feats.transform(test)
    sgd = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=20, tol=None, random_state=0, n_jobs=-1)
    models = {"scikit-learn": sgd, "perceptron": Perceptron(epochs=5), "softmax": Softmax(), "svm": LinearSVM()}
    for name, model in models.items():
        preds[name] = model.fit(X, y).predict(Xt)

    for name, pred in preds.items():
        report(name, metrics.accuracy, yt, pred, new)
    for name, pred in preds.items():
        print(f"  {name:22s} macro F1 {metrics.macro_f1(yt, pred):.3f}")


def amount():
    train, amounts = get("train", "amount")
    test, amounts_t = get("test", "amount")
    y, yt = np.log10(amounts), np.log10(amounts_t)
    new = new_subjects(train, test)
    print(f"amount, {len(yt)} contracts, MAE on log10")

    report("naive", metrics.mae, yt, np.full(len(yt), np.median(y)), new)
    feats = Features().fit(train)
    X, Xt = feats.transform(train), feats.transform(test)
    report("scikit-learn", metrics.mae, yt, Ridge(alpha=3).fit(X, y).predict(Xt), new)
    report("my ridge", metrics.mae, yt, linear.RidgeGD(alpha=3, n_iter=1000).fit(X, y).predict(Xt), new)

    feats = Features(degree=3, crosses=[("division", "procedure")]).fit(train)
    model = linear.RidgeGD(alpha=3, n_iter=1000).fit(feats.transform(train), y)
    report("my ridge, feature maps", metrics.mae, yt, model.predict(feats.transform(test)), new)


def single_bid():
    train, offers = get("train", "single_bid")
    valid, offers_v = get("valid", "single_bid")
    test, offers_t = get("test", "single_bid")
    y, yv, yt = [(o == 1).astype(int) for o in (offers, offers_v, offers_t)]
    new = new_subjects(train, test)
    print(f"single bid, {len(yt)} contracts, {100 * yt.mean():.1f} % single, average precision")

    ap = metrics.average_precision
    report("naive", ap, yt, np.zeros(len(yt)), new)

    feats = CountFeatures().fit(train)
    nb = NaiveBayes(alpha=0.1).fit(feats.transform(train), y)
    report("naive Bayes", ap, yt, nb.predict_proba(feats.transform(test))[:, 1], new)
    tree = DecisionTree(max_depth=8).fit(feats.table(train).toarray(), y)
    report("decision tree", ap, yt, tree.predict_proba(feats.table(test).toarray()), new)

    full = Features().fit(train)
    X, Xt = full.transform(train), full.transform(test)
    ref = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    report("scikit-learn", ap, yt, ref.predict_proba(Xt)[:, 1], new)
    mine = Softmax(lr=2.0, epochs=30).fit(X, y)
    score = mine.predict_proba(Xt)[:, 1]
    report("my logistic regression", ap, yt, score, new)

    # the threshold comes from the validation set, not from the test
    t = metrics.best_threshold(yv, mine.predict_proba(full.transform(valid))[:, 1])
    pred = score >= t
    print(f"  threshold {t:.2f}: precision {yt[pred].mean():.3f}  recall {pred[yt == 1].mean():.3f}"
          f"  alerts {100 * pred.mean():.0f} %")


if __name__ == "__main__":
    sector()
    amount()
    single_bid()
