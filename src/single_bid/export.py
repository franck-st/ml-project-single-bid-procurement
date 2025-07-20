"""model to json, for the demo"""

import json

from single_bid.ml.text import STOPWORDS


def export_model(path, features, model, threshold):
    # two classes: only the difference between the two columns of W matters
    w = model.W[:, 1] - model.W[:, 0]
    words = sorted(features.tfidf.vocab, key=features.tfidf.vocab.get)
    start = len(words)

    # same order as Features.transform: text, categories, numbers
    columns = {}
    for name, encoder in features.categorical.items():
        values = sorted(encoder.index, key=encoder.index.get)
        columns[name] = {v: round(float(x), 4) for v, x in zip(values, w[start:])}
        start += len(values)

    numbers = {}
    for name, scaler in features.numeric.items():
        numbers[name] = {"mean": float(scaler.mean), "std": float(scaler.std), "weight": float(w[start])}
        start += 1

    content = {
        "bias": float(model.b[1] - model.b[0]),
        "threshold": round(float(threshold), 3),
        "stopwords": sorted(STOPWORDS),
        "words": {t: [round(float(i), 4), round(float(x), 4)]
                  for t, i, x in zip(words, features.tfidf.idf, w)},
        "columns": columns,
        "numbers": numbers,
    }
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(content, f, ensure_ascii=False, separators=(",", ":"))
