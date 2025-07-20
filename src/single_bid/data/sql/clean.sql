-- cleaning rules. A wrong value becomes NULL, a line is dropped only when
-- there is no subject to read.
COPY (
    WITH t AS (
        SELECT *,
            -- the first two digits of the CPV code, only if the division exists
            CASE WHEN regexp_matches(codeCPV, '^[0-9]{8}') AND substr(codeCPV, 1, 2) IN (
                '03','09','14','15','16','18','19','22','24','30','31','32','33','34','35',
                '37','38','39','41','42','43','44','45','48','50','51','55','60','63','64',
                '65','66','70','71','72','73','75','76','77','79','80','85','90','92','98')
            THEN substr(codeCPV, 1, 2) END AS cpv_division
        FROM 'data/processed/frozen.parquet'
    )
    SELECT uid,
        trim(objet) AS objet,
        -- a code with a wrong division is a wrong code
        CASE WHEN cpv_division IS NOT NULL THEN codeCPV END AS codeCPV,
        cpv_division,
        -- same procedure written in several ways
        replace(replace(procedure, '’', ''''), 'd offres', 'd''offres') AS procedure,
        type,
        nature,
        CASE WHEN dureeMois BETWEEN 1 AND 120 THEN dureeMois END AS dureeMois,
        formePrix,
        -- "A, B", "b, a" and "a, b, a" are the same thing
        array_to_string(list_sort(list_distinct(string_split(lower(typesPrix), ', '))), ', ') AS typesPrix,
        array_to_string(list_sort(list_distinct(string_split(lower(techniques), ', '))), ', ') AS techniques,
        acheteur_categorie, acheteur_departement_code, acheteur_population,
        -- under 1000 euros or over 100 millions it is most likely a typo
        CASE WHEN montant BETWEEN 1000 AND 1e8 THEN montant END AS montant,
        CASE WHEN offresRecues BETWEEN 1 AND 100 THEN offresRecues END AS offresRecues,
        dateNotification
    FROM t
    WHERE length(trim(coalesce(objet, ''))) >= 5
      -- some buyers hide the subject, there is nothing to learn from it
      AND lower(trim(objet)) NOT IN ('donnée protégée', 'données protégées')
    ORDER BY uid
) TO 'data/processed/clean.parquet' (FORMAT parquet);
