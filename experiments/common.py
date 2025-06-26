"""matrices for the experiments"""

import numpy as np
from scipy import sparse

from single_bid.data.load import load
from single_bid.ml.features import cross, polynomial
from single_bid.ml.preprocessing import OneHot, Scaler
from single_bid.ml.tfidf import TfIdf

NUMERIC = ["dureeMois", "log_population"]


def clean_columns(data):
    """duckdb arrays -> numpy"""
    out = {}
    for name, col in data.items():
        if name in ("dureeMois", "acheteur_population"):
            out[name] = np.ma.filled(col.astype(float), np.nan)
        else:
            out[name] = np.ma.filled(col, "?")
    if "codeCPV" in out:
        out["division"] = np.array([c[:2] for c in out.pop("codeCPV")], dtype=object)
    if "acheteur_population" in out:
        out["log_population"] = np.log10(out.pop("acheteur_population") + 1)
    return out


def get(split, task):
    data, y = load(split, task)
    return clean_columns(data), np.asarray(np.ma.filled(y))


class Features:
    """tfidf + the other columns"""

    def __init__(self, only_text=False, max_words=20000, degree=1, crosses=()):
        self.only_text = only_text
        self.degree = degree
        self.crosses = crosses
        self.tfidf = TfIdf(max_words=max_words)

    def fit(self, data):
        data = self.add_crosses(data)
        self.tfidf.fit(data["objet"])
        self.categorical = {}
        self.numeric = {}
        if not self.only_text:
            for name, col in data.items():
                if name in NUMERIC:
                    self.numeric[name] = Scaler().fit(col)
                elif name != "objet":
                    self.categorical[name] = OneHot().fit(col)
        return self

    def add_crosses(self, data):
        data = dict(data)
        for a, b in self.crosses:
            data[a + "_x_" + b] = cross(data[a], data[b])
        return data

    def transform(self, data):
        data = self.add_crosses(data)
        blocks = [self.tfidf.transform(data["objet"])]
        for name, encoder in self.categorical.items():
            blocks.append(encoder.transform(data[name]))
        for name, scaler in self.numeric.items():
            z = scaler.transform(data[name])
            blocks.append(sparse.csr_matrix(polynomial(z, self.degree)))
        return sparse.hstack(blocks, format="csr")
