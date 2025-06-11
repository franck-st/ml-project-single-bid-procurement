"""loads the data"""

import duckdb

from single_bid.data import columns

# lines that can be used for each task
KEEP = {
    "sector": "cpv_division IS NOT NULL",
    "amount": "montant IS NOT NULL",
    # without advertising or competition there is only one bid anyway
    "single_bid": "offresRecues IS NOT NULL AND coalesce(procedure, '') NOT ILIKE '%sans publicit%'",
}


def load(split, task):
    """features and target of a split"""
    cols = columns.features(task)
    target = columns.TARGET[task]
    query = f"""
        SELECT {', '.join(cols + [target])}
        FROM 'data/processed/{split}.parquet'
        WHERE {KEEP[task]}
    """
    data = duckdb.sql(query).fetchnumpy()
    y = data.pop(target)
    return data, y
