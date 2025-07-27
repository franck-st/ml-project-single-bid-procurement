import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from single_bid.ml.text import tokenize
from single_bid.ml.tfidf import TfIdf

TEXTS = [
    "Travaux de voirie rue de la gare",
    "Fourniture de repas pour la cantine",
    "Travaux de réfection de la toiture de la cantine",
    "Maintenance des ascenseurs",
    "",
]


def test_same_numbers_as_sklearn():
    ours = TfIdf(min_df=1).fit(TEXTS).transform(TEXTS)
    theirs = TfidfVectorizer(analyzer=tokenize).fit_transform(TEXTS)
    np.testing.assert_allclose(ours.toarray(), theirs.toarray())


def test_ties_are_alphabetical():
    tfidf = TfIdf(max_words=1).fit(["voirie toiture"] * 3)
    assert list(tfidf.vocab) == ["toiture"]
