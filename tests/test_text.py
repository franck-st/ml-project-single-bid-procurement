import numpy as np

from single_bid.ml import stats, text


def test_tokenize():
    words = text.tokenize("Réfection de la voirie d'ALBI - lot 2")
    assert words == ["refection", "voirie", "albi", "lot"]


def test_zipf_finds_the_exponent():
    ranks = np.arange(1, 2001)
    assert abs(stats.zipf_mle(ranks ** -1.3) - 1.3) < 0.01
