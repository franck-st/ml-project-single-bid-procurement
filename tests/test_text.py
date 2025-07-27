import numpy as np

from single_bid.ml import stats, text


def test_tokenize():
    words = text.tokenize("Réfection de la voirie d'ALBI - lot 2")
    assert words == ["refection", "voirie", "albi", "lot"]


def test_zipf_finds_the_exponent():
    ranks = np.arange(1, 2001)
    assert abs(stats.zipf_mle(ranks ** -1.3) - 1.3) < 0.01


def test_bootstrap_interval_contains_the_mean():
    x = np.random.default_rng(0).normal(size=500)
    low, high = stats.bootstrap(lambda a, b: np.mean(a), x, x)
    assert low < x.mean() < high


def test_tokenize_random_strings():
    # fuzzing: any mix of characters, only clean words must come out
    rng = np.random.default_rng(0)
    alphabet = list("abcdeéÉàçœŒ ABC0123'’-_/.,;()\n\t°º€") + ["\u0301", "ﬁ", "İ"]
    for i in range(2000):
        s = "".join(rng.choice(alphabet, rng.integers(0, 40)))
        for w in text.tokenize(s):
            assert len(w) > 1 and w not in text.STOPWORDS
            assert w.isascii() and w.isalpha() and w.islower()
