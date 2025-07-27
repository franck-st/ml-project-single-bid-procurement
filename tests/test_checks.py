from pathlib import Path

import duckdb
import pytest

from single_bid.data import prepare


def check(montant):
    duckdb.sql(f"""
        COPY (SELECT 'a' AS uid, 'Voirie' AS objet, 12 AS dureeMois, {montant} AS montant,
                     2 AS offresRecues, DATE '2024-05-01' AS dateNotification)
        TO 'data/processed/clean.parquet' (FORMAT parquet)
    """)
    duckdb.connect().execute((prepare.SQL_DIR / "checks.sql").read_text(encoding="utf-8"))


def test_constraints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data/processed").mkdir(parents=True)

    check(5000)
    with pytest.raises(duckdb.ConstraintException):
        check(3)
