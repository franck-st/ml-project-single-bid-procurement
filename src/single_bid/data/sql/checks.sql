-- integrity constraints on the cleaned data, the insert fails if a line breaks one
CREATE TABLE contracts (
    uid VARCHAR PRIMARY KEY,
    objet VARCHAR NOT NULL,
    dureeMois INTEGER CHECK (dureeMois BETWEEN 1 AND 120),
    montant DOUBLE CHECK (montant BETWEEN 1000 AND 1e8),
    offresRecues INTEGER CHECK (offresRecues BETWEEN 1 AND 100),
    dateNotification DATE NOT NULL
);

INSERT INTO contracts
SELECT uid, objet, dureeMois, montant, offresRecues, dateNotification
FROM 'data/processed/clean.parquet'
WHERE dateNotification IS NOT NULL;

-- quick look month by month
CREATE VIEW per_month AS
SELECT date_trunc('month', dateNotification) AS month, count(*) AS contracts,
       avg((offresRecues = 1)::INTEGER) AS single_bid_share
FROM contracts
GROUP BY 1;
