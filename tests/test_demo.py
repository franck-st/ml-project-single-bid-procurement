"""js and python give the same score"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from common import Features  # noqa: E402
from single_bid.export import export_model  # noqa: E402
from single_bid.ml.softmax import Softmax  # noqa: E402

SUBJECTS = [
    "Réfection des ascenseurs",
    "Travaux de voirie",
    "Maintenance des ascenseurs de l'hôpital",
    "Fourniture de repas, repas froids",
]
PROCEDURES = ["Procédure adaptée", "Appel d'offres ouvert"]


def toy_data(n=200):
    rng = np.random.default_rng(0)
    population = rng.integers(100, 50000, n).astype(float)
    population[::7] = np.nan  # not a town
    data = {
        "objet": np.array([SUBJECTS[i] for i in rng.integers(0, 4, n)], dtype=object),
        "procedure": np.array([PROCEDURES[i] for i in rng.integers(0, 2, n)], dtype=object),
        "dureeMois": rng.integers(1, 48, n).astype(float),
        "log_population": np.log10(population + 1),
    }
    return data, population, rng.integers(0, 2, n)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_score_like_python(tmp_path):
    data, population, y = toy_data()
    feats = Features().fit(data)
    model = Softmax(lr=1.0, epochs=5).fit(feats.transform(data), y)
    export_model(tmp_path / "m.json", feats, model, 0.5)
    expected = model.predict_proba(feats.transform(data))[:10, 1]

    contracts = [
        {
            "subject": data["objet"][i],
            "procedure": data["procedure"][i],
            "dureeMois": str(data["dureeMois"][i]),
            "acheteur_population": "" if np.isnan(population[i]) else str(population[i]),
        }
        for i in range(10)
    ]
    code = f"""
        const {{ score }} = require({json.dumps(str(ROOT / "web" / "score.js"))});
        const model = require({json.dumps(str(tmp_path / "m.json"))});
        const contracts = {json.dumps(contracts)};
        console.log(JSON.stringify(contracts.map((c) => score(model, c.subject, c).probability)));
    """
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", check=True)

    np.testing.assert_allclose(json.loads(out.stdout), expected, atol=1e-3)
