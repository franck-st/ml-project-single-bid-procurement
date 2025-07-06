"""the map : pca, kmeans and knn"""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import get
from single_bid.ml import metrics
from single_bid.ml.kmeans import KMeans
from single_bid.ml.knn import knn_predict
from single_bid.ml.pca import PCA
from single_bid.ml.tfidf import TfIdf

K = 20

train, y = get("train", "sector")
tfidf = TfIdf(max_words=2000).fit(train["objet"])
X = tfidf.transform(train["objet"]).tocsr()
words = np.array(sorted(tfidf.vocab, key=tfidf.vocab.get))

pca = PCA(2).fit(X)
Z = pca.transform(X)
print("variance explained by 2 components:", np.round(100 * pca.explained_ratio, 1), "%")

km = KMeans(k=K, n_iter=30).fit(X)
print("\ncluster  size  main division (share)  heaviest words")
pure = 0
for j in range(K):
    members = km.labels == j
    division, count = Counter(y[members]).most_common(1)[0]
    pure += count
    top = words[np.argsort(km.centers[j])[::-1][:5]]
    print(f"{j:4d} {members.sum():7d}   {division} ({100 * count / members.sum():3.0f} %)   {', '.join(top)}")
print(f"purity: {pure / len(y):.3f}")

# the map, black and white, cluster numbers on the centers
sample = np.random.default_rng(0).choice(len(y), 20000, replace=False)
plt.figure(figsize=(8, 6))
plt.scatter(Z[sample, 0], Z[sample, 1], s=2, c="0.65", linewidths=0)
for j, (cx, cy) in enumerate(pca.transform(km.centers)):
    plt.text(cx, cy, str(j), ha="center", va="center", fontsize=9)
plt.xlabel("first component")
plt.ylabel("second component")
plt.tight_layout()
plt.savefig("docs/map.png", dpi=110)

# nearest neighbours on samples, the full set would be too long
rng = np.random.default_rng(1)
tr = rng.choice(len(y), 50000, replace=False)
valid, yv = get("valid", "sector")
va = rng.choice(len(yv), 5000, replace=False)
Xv = tfidf.transform(valid["objet"]).tocsr()[va]
pred = knn_predict(X[tr], y[tr], Xv, k=5)
print(f"\nkNN (k=5, 2000 words, 50 000 examples): accuracy {metrics.accuracy(yv[va], pred):.3f}")
