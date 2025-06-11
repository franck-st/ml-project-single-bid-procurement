import pytest

from single_bid.data import columns

# things we only know after the award
FORBIDDEN = [
    "montant", "offresRecues", "titulaire_id", "titulaire_nom",
    "dureeRestanteMois", "sousTraitanceDeclaree", "typeGroupementOperateurs",
]


@pytest.mark.parametrize("task", ["sector", "amount", "single_bid"])
def test_no_forbidden_column(task):
    cols = columns.features(task)
    assert not set(cols) & set(FORBIDDEN)
    assert columns.TARGET[task] not in cols


def test_sector_does_not_see_the_cpv():
    cols = columns.features("sector")
    assert "codeCPV" not in cols
    assert "type" not in cols
