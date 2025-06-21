"""estimators from the proba course"""

import numpy as np


def proportion(y):
    """p and half width of the 95% interval"""
    n = len(y)
    p = np.mean(y)
    return p, 1.96 * np.sqrt(p * (1 - p) / n)


def zipf_mle(freqs, lo=0.5, hi=3.0):
    """zipf exponent by max likelihood"""
    f = np.sort(np.asarray(freqs, dtype=float))[::-1]
    log_rank = np.log(np.arange(1, len(f) + 1))
    total = f.sum()

    def loglik(s):
        return -s * np.dot(f, log_rank) - total * np.log(np.sum(np.exp(-s * log_rank)))

    # only one maximum, a ternary search is enough
    for i in range(60):
        a = lo + (hi - lo) / 3
        b = hi - (hi - lo) / 3
        if loglik(a) < loglik(b):
            lo = a
        else:
            hi = b
    return (lo + hi) / 2


def bootstrap(metric, y, pred, n=200, seed=0):
    """95% interval by bootstrap"""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    values = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        values.append(metric(y[i], pred[i]))
    return np.quantile(values, [0.025, 0.975])
