# ml-project-single-bid-procurement

Which public contracts are likely to receive only one bid?

A data science project that brings together what I learned in L3 computer science (third year), using French public procurement open data. The learning algorithms are rewritten by hand,  then compared with scikit-learn.

Project period: June and July 2025.

## What the tool should estimate

- the sector of a contract (CPV code) from its subject;
- the order of magnitude of its amount;
- the risk that it receives only one bid, with the words that weigh in the score.

There is also a map of public purchases (PCA and k-means).


## Status

Data pipeline, evaluation protocol, the three models, the map and the demo are done. Results on the validation set (January and February 2025):

| task | naive | scikit-learn | my code |
|---|---|---|---|
| sector, accuracy | 0.374 | 0.784 | 0.780 |
| amount, MAE on log10 | 0.546 | 0.440 | 0.437 |
| single bid, average precision | 0.202 | 0.405 | 0.405 |

The test set is kept for the very end.

The single-bid score is weak: at the best threshold, only one alert out of three is right.

## Demo

A small page estimates the risk for a contract you type, and shows the words that weigh. On your machine:

```
uv run python -m http.server -d web
```

then open http://localhost:8000.

## The map

![map of public purchases](docs/map.png)

Contracts placed by PCA on the words of their subject (20 000 of them drawn). The numbers are the centers of the 20 k-means clusters.
The two axes explain only about 2 % of the variance, so don't read too much in the distances.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -m single_bid.data.download   # about 280 MB
uv run python -m single_bid.data.prepare
uv run pytest
uv run python experiments/e02_baselines.py
uv run python experiments/e03_amount.py
uv run python experiments/e04_sector.py     # a few minutes
uv run python experiments/e05_map.py
uv run python experiments/e06_single_bid.py
uv run python experiments/e07_export_demo.py   # writes web/model.json
```

To read:

- the [project brief](docs/project-brief.md): scope, data, leakage rules and courses used;
- the [task analysis](docs/task-analysis.md): inputs, outputs, metrics and baselines;
- the [data notes](docs/data-notes.md)
