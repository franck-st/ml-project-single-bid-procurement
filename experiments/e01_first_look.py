"""first look at the data"""

from collections import Counter

import duckdb
import numpy as np

from single_bid.data.columns import ALLOWED
from single_bid.data.load import load
from single_bid.ml import stats
from single_bid.ml.text import tokenize

TRAIN = "'data/processed/train.parquet'"

n = duckdb.sql(f"SELECT count(*) FROM {TRAIN}").fetchone()[0]
print("training contracts:", n)

print("\nempty values:")
for col in ALLOWED + ["montant", "offresRecues"]:
    missing = duckdb.sql(f"SELECT count(*) FROM {TRAIN} WHERE {col} IS NULL").fetchone()[0]
    if missing:
        print(f"  {col:28s} {100 * missing / n:5.1f} %")

# publication delay, as it could be seen on 31 May 2025. Only the contracts of
# the first half of 2024, the recent ones did not have time to show up
delay = duckdb.sql("""
    SELECT quantile_cont(datePublicationDonnees - dateNotification, [0.5, 0.75, 0.9])
    FROM 'data/raw/decp.parquet'
    WHERE modification_id = 0
      AND dateNotification BETWEEN DATE '2024-01-01' AND DATE '2024-06-30'
      AND datePublicationDonnees <= DATE '2025-05-31'
""").fetchone()[0]
print("\npublication delay in days (median, 75%, 90%):", delay)

months = duckdb.sql("""
    SELECT month(dateNotification) AS m, count(*)
    FROM 'data/processed/frozen.parquet'
    WHERE year(dateNotification) = 2025 AND month(dateNotification) <= 5
    GROUP BY m ORDER BY m
""").fetchall()
print("contracts per month in 2025:", months)

_, offers = load("train", "single_bid")
p, half = stats.proportion(np.asarray(offers) == 1)
print(f"\nsingle bid: {100 * p:.1f} % +- {100 * half:.1f} ({len(offers)} contracts)")

_, amount = load("train", "amount")
logs = np.log10(np.asarray(amount))
print(f"log10(amount): mean {logs.mean():.2f}, std {logs.std():.2f}")

counts = Counter()
for (subject,) in duckdb.sql(f"SELECT objet FROM {TRAIN}").fetchall():
    counts.update(tokenize(subject))
print(f"\n{sum(counts.values())} words, {len(counts)} different ones")
print("most common:", [w for w, c in counts.most_common(15)])
print(f"Zipf exponent (max likelihood): {stats.zipf_mle(list(counts.values())):.2f}")
once = sum(1 for c in counts.values() if c == 1)
print(f"seen only once: {100 * once / len(counts):.0f} % of the vocabulary")
