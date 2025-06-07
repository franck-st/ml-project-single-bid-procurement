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

Framing done. The code is just starting.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

To read:

- the [project brief](docs/project-brief.md): scope, data, leakage rules and courses used;
- the [task analysis](docs/task-analysis.md): inputs, outputs, metrics and baselines;
- the [data notes](docs/data-notes.md)
