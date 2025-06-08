"""loads the data"""

import duckdb

from single_bid.data import columns


def load(split, task):
    """features and target of a split"""
    cols = columns.features(task)
    target = columns.TARGET[task]
    query = f"SELECT {', '.join(cols + [target])} FROM 'data/processed/{split}.parquet'"
    data = duckdb.sql(query).fetchnumpy()
    y = data.pop(target)
    return data, y
