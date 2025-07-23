"""runs the sql files"""

from pathlib import Path

import duckdb

SQL_DIR = Path(__file__).parent / "sql"
OUT = Path("data/processed")

STEPS = ["freeze", "clean", "split", "checks"]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for step in STEPS:
        print("running", step)
        con.execute((SQL_DIR / f"{step}.sql").read_text(encoding="utf-8"))

    for name in ["frozen", "clean", "train", "valid", "test"]:
        n = con.execute(f"SELECT count(*) FROM 'data/processed/{name}.parquet'").fetchone()[0]
        print(f"{name}: {n} contracts")


if __name__ == "__main__":
    run()
