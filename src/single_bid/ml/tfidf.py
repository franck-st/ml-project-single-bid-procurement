"""tfidf like sklearn"""

from collections import Counter

import numpy as np
from scipy import sparse

from single_bid.ml.text import tokenize


class TfIdf:
    def __init__(self, max_words=20000, min_df=3):
        self.max_words = max_words
        self.min_df = min_df

    def fit(self, texts):
        df = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        # most frequent words, alphabetical order when the counts are equal
        words = sorted((w for w in df if df[w] >= self.min_df), key=lambda w: (-df[w], w))
        words = sorted(words[: self.max_words])
        self.vocab = {w: i for i, w in enumerate(words)}
        counts = np.array([df[w] for w in words])
        self.idf = np.log((1 + len(texts)) / (1 + counts)) + 1
        return self

    def counts(self, texts):
        data, cols, starts = [], [], [0]
        for text in texts:
            seen = Counter(self.vocab[w] for w in tokenize(text) if w in self.vocab)
            cols.extend(seen.keys())
            data.extend(seen.values())
            starts.append(len(cols))
        m = sparse.csr_matrix((data, cols, starts), shape=(len(texts), len(self.vocab)), dtype=float)
        m.sort_indices()
        return m

    def transform(self, texts):
        m = self.counts(texts) @ sparse.diags(self.idf)
        norm = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
        norm[norm == 0] = 1
        return sparse.diags(1 / norm) @ m
