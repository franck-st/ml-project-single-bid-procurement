from pathlib import Path

import duckdb

from single_bid.data import prepare


def freeze(subjects):
    """one contract written on several lines, only the subject changes"""
    lines = ", ".join(f"('{s}')" for s in subjects)
    duckdb.sql(f"""
        COPY (SELECT 'a' AS uid, objet, NULL AS codeCPV, NULL AS procedure, NULL AS type,
                NULL AS nature, NULL AS dureeMois, NULL AS formePrix, NULL AS typesPrix,
                NULL AS techniques, NULL AS acheteur_categorie, NULL AS acheteur_departement_code,
                NULL AS acheteur_population, 100 AS montant, NULL AS offresRecues,
                DATE '2024-05-01' AS dateNotification, 0 AS modification_id,
                DATE '2024-06-01' AS datePublicationDonnees, '1' AS titulaire_id
            FROM (VALUES {lines}) AS v(objet))
        TO 'data/raw/decp.parquet' (FORMAT parquet)
    """)
    duckdb.connect().execute((prepare.SQL_DIR / "freeze.sql").read_text(encoding="utf-8"))
    return duckdb.sql("SELECT objet FROM 'data/processed/frozen.parquet'").fetchall()


def test_same_line_whatever_the_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data/raw").mkdir(parents=True)
    Path("data/processed").mkdir()

    assert freeze(["Voirie", "Toiture"]) == freeze(["Toiture", "Voirie"]) == [("Toiture",)]
