"""writes web/model.json"""

from common import Features
from e06_single_bid import load_data
from single_bid.export import export_model
from single_bid.ml import metrics
from single_bid.ml.softmax import Softmax

train, y, valid, yv = load_data()
feats = Features().fit(train)
model = Softmax(lr=2.0, epochs=30).fit(feats.transform(train), y)

score = model.predict_proba(feats.transform(valid))[:, 1]
threshold = metrics.best_threshold(yv, score)

export_model("web/model.json", feats, model, threshold)
print(f"web/model.json written, AP {metrics.average_precision(yv, score):.3f}, threshold {threshold:.2f}")
