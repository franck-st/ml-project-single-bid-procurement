-- split by notification date, not at random: we don't want to learn from the future
COPY (
    SELECT * FROM 'data/processed/frozen.parquet'
    WHERE dateNotification BETWEEN DATE '2024-01-01' AND DATE '2024-12-31'
) TO 'data/processed/train.parquet' (FORMAT parquet);

COPY (
    SELECT * FROM 'data/processed/frozen.parquet'
    WHERE dateNotification BETWEEN DATE '2025-01-01' AND DATE '2025-02-28'
) TO 'data/processed/valid.parquet' (FORMAT parquet);

-- test set, do not look at it before the end
COPY (
    SELECT * FROM 'data/processed/frozen.parquet'
    WHERE dateNotification BETWEEN DATE '2025-03-01' AND DATE '2025-04-30'
) TO 'data/processed/test.parquet' (FORMAT parquet);
