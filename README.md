# ml-project-single-bid-procurement

Which public contracts are likely to receive only one bid?

A data science project that brings together what I learned in L3 computer science (third year), using French public procurement open data. The learning algorithms are rewritten by hand,  then compared with scikit-learn. It is a training project, not a tool to rely on.

Project period: June and July 2025.

## What the tool should estimate

- the sector of a contract (CPV code) from its subject;
- the order of magnitude of its amount;
- the risk that it receives only one bid, with the words that weigh in the score.

There is also a map of public purchases (PCA and k-means).


## Results

On the test set (March and April 2025), used once at the end:

| task | naive | scikit-learn | my code |
|---|---|---|---|
| sector, accuracy | 0.390 | 0.785 | 0.786 |
| amount, MAE on log10 | 0.545 | 0.426 | 0.422 |
| single bid, average precision | 0.196 | 0.403 | 0.405 |

For the amount, my model uses feature maps that the scikit-learn one does not have. With the same features it gets 0.425.
Validation scores, intervals and the other models are in the [experiment log](EXPERIMENTS.md).

## Limits

- The single-bid score is weak: at the threshold, only one alert out of three is right. A single bid also proves nothing on its own.
- The amount is an order of magnitude, typically wrong by a factor 2.6.
- March and April 2025 are not complete, only what was published by 31 May 2025. Buyers who publish fast weigh more.
- 17.7 % of the contracts have no bid count, I don't know if they look like the others.
- The small sectors are badly predicted (macro F1 0.56).
- French subjects only.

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
uv run python experiments/run_all.py   # downloads about 280 MB, then everything, about 20 minutes
uv run pytest
```

Each script of `experiments/` can also be run alone, after `uv run python -m single_bid.data.prepare`.

To read:

- the [project brief](docs/project-brief.md): scope, data, leakage rules and courses used;
- the [task analysis](docs/task-analysis.md): inputs, outputs, metrics and baselines;
- the [data notes](docs/data-notes.md): cleaning rules and what I found;
- the [maths notes](docs/maths.md): the gradients;
- the [model card](docs/model-card.md) of the single-bid model;
- the [experiment log](EXPERIMENTS.md).
