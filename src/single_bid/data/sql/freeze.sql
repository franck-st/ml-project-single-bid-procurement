-- the data as it could be seen at the end of may 2025,
-- initial version of each contract only (no amendments)
COPY (
    SELECT uid, objet, codeCPV, procedure, type, nature, dureeMois, formePrix,
           typesPrix, techniques, acheteur_categorie, acheteur_departement_code,
           acheteur_population, montant, offresRecues, dateNotification
    FROM read_parquet('data/raw/decp.parquet')
    WHERE modification_id = 0
      AND datePublicationDonnees <= DATE '2025-05-31'
    -- there is one line per supplier, we keep one line per contract
    -- all the columns in the ORDER BY: with ties the line kept changed from one run to the other
    QUALIFY row_number() OVER (PARTITION BY uid ORDER BY titulaire_id, montant, dateNotification,
        objet, codeCPV, procedure, type, nature, dureeMois, formePrix, typesPrix, techniques,
        acheteur_categorie, acheteur_departement_code, acheteur_population, offresRecues) = 1
    ORDER BY uid
) TO 'data/processed/frozen.parquet' (FORMAT parquet);
