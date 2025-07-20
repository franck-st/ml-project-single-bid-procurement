from pathlib import Path

import duckdb

from single_bid.data import prepare


def test_cleaning_rules(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data/processed").mkdir(parents=True)

    # one good line, one with only bad values, one without subject
    duckdb.sql("""
        COPY (SELECT * FROM (VALUES
            ('a', 'Travaux de voirie', '45233000-9', 'Appel d’offres ouvert', 12, 50000.0, 3, 'Sans objet, Accord-cadre, accord-cadre'),
            ('b', 'Achat de papier', '00000000-0', 'Procédure adaptée', 999, 1.0, 0, NULL),
            ('c', '  ', '30197630-1', NULL, 6, 2000.0, 1, NULL),
            ('d', 'Donnée protégée', '45233000-9', NULL, 6, 2000.0, 1, NULL)
        ) AS v(uid, objet, codeCPV, procedure, dureeMois, montant, offresRecues, techniques),
        (SELECT NULL AS type, NULL AS nature, NULL AS formePrix, NULL::VARCHAR AS typesPrix,
                NULL AS acheteur_categorie,
                NULL AS acheteur_departement_code, NULL AS acheteur_population,
                DATE '2024-05-01' AS dateNotification))
        TO 'data/processed/frozen.parquet' (FORMAT parquet)
    """)
    duckdb.connect().execute((prepare.SQL_DIR / "clean.sql").read_text(encoding="utf-8"))

    rows = duckdb.sql("""
        SELECT uid, cpv_division, procedure, dureeMois, montant, offresRecues, codeCPV, techniques
        FROM 'data/processed/clean.parquet'
    """).fetchall()
    assert rows == [
        ("a", "45", "Appel d'offres ouvert", 12, 50000.0, 3, "45233000-9", "accord-cadre, sans objet"),
        ("b", None, "Procédure adaptée", None, None, None, None, None),
    ]
