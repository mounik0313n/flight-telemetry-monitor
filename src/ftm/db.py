"""Thin DuckDB helpers. One file database; tables are replaced on each stage run."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd


@contextmanager
def connect(db_path: Path, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    if read_only and not Path(db_path).exists():
        raise FileNotFoundError(f"{db_path} not found - run `python -m ftm ingest` first")
    con = duckdb.connect(str(db_path), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def replace_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    con.register("_tmp_df", df)
    try:
        con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _tmp_df')
    finally:
        con.unregister("_tmp_df")


def replace_table_from_parquet(con: duckdb.DuckDBPyConnection, name: str, path: Path) -> None:
    con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM read_parquet(?)', [str(path)])


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    q = "SELECT count(*) FROM information_schema.tables WHERE table_name = ?"
    return bool(con.execute(q, [name]).fetchone()[0])


def read_table(con: duckdb.DuckDBPyConnection, name: str, where: str = "", params=None) -> pd.DataFrame:
    sql = f'SELECT * FROM "{name}"' + (f" WHERE {where}" if where else "")
    return con.execute(sql, params or []).df()
